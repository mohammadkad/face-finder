"""Face engine: detection + embeddings (InsightFace), scanning, matching, auto-discovery.

Pipeline
--------
1. SCAN      every photo -> faces (box + 512-d ArcFace embedding) stored in SQLite.
             Only new/changed files are processed on later runs.
2. REFERENCE people/<Name>/*.jpg -> "prototype" embeddings for each named person.
3. MATCH     each face is compared with every person's prototypes (cosine similarity,
             mean of the best k). Best person above the threshold wins. One person can
             appear only once per photo; several different people per photo are fine.
4. DISCOVER  faces nobody matched are clustered; every big-enough cluster becomes an
             automatic "Person 001, 002 ..." that you can rename or merge later.
"""
import logging
import os
import re
import shutil
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import config
import db as dbm

log = logging.getLogger("facefinder")
Image.MAX_IMAGE_PIXELS = 400_000_000
try:  # optional: iPhone photos
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass


class Control:
    """Progress/cancel hooks handed to long running functions."""

    def __init__(self, progress=None, cancel=None):
        self._progress = progress
        self._cancel = cancel

    def progress(self, **kw):
        if self._progress:
            self._progress(**kw)

    def cancelled(self):
        return bool(self._cancel and self._cancel.is_set())


# =============================================================================
# model
# =============================================================================
_model = None
_model_key = None
_model_lock = threading.Lock()


def get_model():
    global _model, _model_key
    s = config.load_settings()
    key = (s["model_name"], int(s["det_size"]), s["use_gpu"], s["model_root"])
    with _model_lock:
        if _model is None or _model_key != key:
            _model = _load_model(s)
            _model_key = key
        return _model


def _load_model(s):
    try:
        import onnxruntime as ort
        from insightface.app import FaceAnalysis
    except ImportError as e:
        raise RuntimeError(
            "insightface / onnxruntime are not installed (%s). Run: pip install -r requirements.txt" % e)
    avail = ort.get_available_providers()
    gpu = "CUDAExecutionProvider" in avail and s["use_gpu"] in ("auto", "yes")
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]
    app = FaceAnalysis(name=s["model_name"], root=os.path.expanduser(s["model_root"]),
                       allowed_modules=["detection", "recognition"], providers=providers)
    det = int(s["det_size"])
    app.prepare(ctx_id=0 if gpu else -1, det_size=(det, det), det_thresh=0.5)
    log.info("Face model %s loaded (%s)", s["model_name"], "GPU" if gpu else "CPU")
    return app


def reset_model():
    global _model, _model_key
    with _model_lock:
        _model = None
        _model_key = None


# =============================================================================
# image loading / detection
# =============================================================================
def load_for_detection(path, max_side):
    """-> (BGR uint8 array, original_width, original_height) with EXIF rotation applied."""
    with Image.open(path) as im:
        ow, oh = im.size
        if im.getexif().get(274, 1) in (5, 6, 7, 8):
            ow, oh = oh, ow
        try:
            im.draft("RGB", (max_side, max_side))      # fast JPEG down-scaling at decode time
        except Exception:
            pass
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.LANCZOS)
        arr = np.asarray(im)[:, :, ::-1].copy()
    return arr, ow, oh


def detect(model, bgr):
    """-> list of dicts with normalised box, size in px, detector score and unit embedding."""
    h, w = bgr.shape[:2]
    out = []
    for f in model.get(bgr):
        emb = getattr(f, "normed_embedding", None)
        if emb is None:
            continue
        x1, y1, x2, y2 = [float(v) for v in f.bbox]
        out.append(dict(
            x1=min(max(x1 / w, 0.0), 1.0), y1=min(max(y1 / h, 0.0), 1.0),
            x2=min(max(x2 / w, 0.0), 1.0), y2=min(max(y2 / h, 0.0), 1.0),
            face_px=float(min(x2 - x1, y2 - y1)), det=float(f.det_score),
            emb=np.asarray(emb, dtype=np.float32)))
    return out


# =============================================================================
# reference photos  (people/<Name>/*.jpg)
# =============================================================================
def safe_name(name):
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .") or "unnamed"


def person_dir(settings, name):
    return Path(settings["people_dir"]) / safe_name(name)


def list_images(folder):
    out = []
    for dp, dn, fn in os.walk(folder):
        for f in sorted(fn):
            if os.path.splitext(f)[1].lower() in config.exts():
                out.append(os.path.abspath(os.path.join(dp, f)))
    return out


def sync_people_folder(conn, ctl=None, only_person=None):
    """Make the DB agree with people/<Name>/ . Returns a small report dict."""
    ctl = ctl or Control()
    s = config.load_settings()
    root = Path(s["people_dir"])
    root.mkdir(parents=True, exist_ok=True)
    report = dict(people=0, added=0, removed=0, problems=[])
    model = None
    seen_paths = set()

    folders = sorted(p for p in root.iterdir()
                     if p.is_dir() and not p.name.startswith((".", "_")))
    for d in folders:
        if only_person and d.name.lower() != safe_name(only_person).lower():
            continue
        pid = dbm.get_or_create_person(conn, d.name, is_auto=0)
        report["people"] += 1
        files = list_images(d)
        ctl.progress(message="Reference photos: %s (%d)" % (d.name, len(files)))
        for p in files:
            seen_paths.add(p)
            st = os.stat(p)
            row = conn.execute("SELECT * FROM ref_files WHERE path=?", (p,)).fetchone()
            if row and abs(row["mtime"] - st.st_mtime) < 1 and row["size"] == st.st_size \
                    and row["person_id"] == pid:
                continue
            if row:
                conn.execute("DELETE FROM ref_files WHERE id=?", (row["id"],))
            status, n_faces, best = "ok", 0, None
            try:
                model = model or get_model()
                img, _, _ = load_for_detection(p, int(s["max_image_side"]))
                dets = detect(model, img)
                n_faces = len(dets)
                if not dets:
                    status = "no_face"
                else:
                    best = max(dets, key=lambda f: (f["x2"] - f["x1"]) * (f["y2"] - f["y1"]))
                    if n_faces > 1:
                        status = "multi"
            except Exception as e:  # unreadable file
                status = "error"
                report["problems"].append("%s: %s" % (os.path.basename(p), e))
            cur = conn.execute(
                "INSERT INTO ref_files(person_id,path,mtime,size,n_faces,status) VALUES(?,?,?,?,?,?)",
                (pid, p, st.st_mtime, st.st_size, n_faces, status))
            if best is not None:
                conn.execute(
                    "INSERT INTO prototypes(person_id,embedding,origin,ref_file_id,quality) "
                    "VALUES(?,?,?,?,?)", (pid, dbm.emb_blob(best["emb"]), "ref", cur.lastrowid, best["det"]))
            report["added"] += 1
            if status == "no_face":
                report["problems"].append("%s/%s: no face found" % (d.name, os.path.basename(p)))
        conn.commit()

    # reference files that disappeared from disk
    if not only_person:
        for r in conn.execute("SELECT id, path FROM ref_files").fetchall():
            if r["path"] not in seen_paths and not os.path.exists(r["path"]):
                conn.execute("DELETE FROM ref_files WHERE id=?", (r["id"],))
                report["removed"] += 1
    if report["added"] or report["removed"]:
        dbm.mark_dirty(conn)
    return report


def add_reference_files(conn, name, storages):
    """Save uploaded photos into people/<name>/ and index them."""
    s = config.load_settings()
    d = person_dir(s, name)
    d.mkdir(parents=True, exist_ok=True)
    saved = 0
    for fs in storages:
        if not fs or not fs.filename:
            continue
        ext = os.path.splitext(fs.filename)[1].lower()
        if ext not in config.exts():
            continue
        base = safe_name(os.path.splitext(os.path.basename(fs.filename))[0])
        target = d / (base + ext)
        i = 1
        while target.exists():
            target = d / ("%s_%d%s" % (base, i, ext))
            i += 1
        fs.save(str(target))
        saved += 1
    report = sync_people_folder(conn, only_person=d.name) if saved else dict(problems=[], added=0)
    return saved, report


# =============================================================================
# people operations (keep folder and DB consistent)
# =============================================================================
def _move_ref_files(conn, s, src_id, src_name, dst_name):
    """Move src's reference photos into dst's folder and update ref_files paths."""
    src_dir, dst_dir = person_dir(s, src_name), person_dir(s, dst_name)
    rows = conn.execute("SELECT id, path FROM ref_files WHERE person_id=?", (src_id,)).fetchall()
    if rows:
        dst_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        old = Path(r["path"])
        target = dst_dir / old.name
        i = 1
        while target.exists():
            target = dst_dir / ("%s_%d%s" % (old.stem, i, old.suffix))
            i += 1
        try:
            if old.exists():
                shutil.move(str(old), str(target))
            conn.execute("UPDATE ref_files SET path=? WHERE id=?", (os.path.abspath(target), r["id"]))
        except OSError:
            pass
    try:
        if src_dir.exists() and not any(src_dir.iterdir()):
            src_dir.rmdir()
    except OSError:
        pass


def merge_people(conn, src_id, dst_id):
    if src_id == dst_id:
        return
    s = config.load_settings()
    src = conn.execute("SELECT * FROM people WHERE id=?", (src_id,)).fetchone()
    dst = conn.execute("SELECT * FROM people WHERE id=?", (dst_id,)).fetchone()
    if not src or not dst:
        return
    _move_ref_files(conn, s, src_id, src["name"], dst["name"])
    # a person may only appear once per photo -> drop the weaker duplicate
    dup = conn.execute(
        "SELECT a.id FROM faces a JOIN faces b ON a.image_id=b.image_id "
        "WHERE a.person_id=? AND b.person_id=?", (src_id, dst_id)).fetchall()
    for r in dup:
        conn.execute("UPDATE faces SET person_id=NULL, score=NULL, margin=NULL WHERE id=?", (r["id"],))
    conn.execute("UPDATE faces SET person_id=? WHERE person_id=?", (dst_id, src_id))
    conn.execute("UPDATE prototypes SET person_id=? WHERE person_id=?", (dst_id, src_id))
    conn.execute("UPDATE ref_files SET person_id=? WHERE person_id=?", (dst_id, src_id))
    conn.execute("DELETE FROM people WHERE id=?", (src_id,))
    if src["is_auto"] == 0 and dst["is_auto"]:
        conn.execute("UPDATE people SET is_auto=0 WHERE id=?", (dst_id,))
    dbm.mark_dirty(conn)


def rename_person(conn, pid, new_name):
    """Rename (auto people become named people). Merges if the name already exists."""
    new_name = new_name.strip()
    if not new_name:
        return pid, "empty"
    s = config.load_settings()
    me = conn.execute("SELECT * FROM people WHERE id=?", (pid,)).fetchone()
    other = dbm.get_person_by_name(conn, new_name)
    if other and other["id"] != pid:
        merge_people(conn, pid, other["id"])
        return other["id"], "merged"
    old_dir, new_dir = person_dir(s, me["name"]), person_dir(s, new_name)
    if old_dir.exists() and not new_dir.exists():
        try:
            os.rename(old_dir, new_dir)
            for r in conn.execute("SELECT id, path FROM ref_files WHERE person_id=?", (pid,)).fetchall():
                new_path = str(new_dir / Path(r["path"]).relative_to(old_dir))
                conn.execute("UPDATE ref_files SET path=? WHERE id=?", (new_path, r["id"]))
        except (OSError, ValueError):
            pass
    conn.execute("UPDATE people SET name=?, is_auto=0 WHERE id=?", (new_name, pid))
    return pid, "renamed"


def delete_person(conn, pid):
    """Forget a person. Reference folder is renamed to _deleted_<name> (never erased)."""
    s = config.load_settings()
    me = conn.execute("SELECT * FROM people WHERE id=?", (pid,)).fetchone()
    if not me:
        return
    d = person_dir(s, me["name"])
    if d.exists():
        target = d.with_name("_deleted_" + d.name)
        i = 1
        while target.exists():
            target = d.with_name("_deleted_%s_%d" % (d.name, i))
            i += 1
        try:
            os.rename(d, target)
        except OSError:
            pass
    conn.execute("UPDATE faces SET status='auto', person_id=NULL, score=NULL, margin=NULL "
                 "WHERE person_id=?", (pid,))
    conn.execute("DELETE FROM people WHERE id=?", (pid,))   # cascades prototypes/ref_files
    dbm.mark_dirty(conn)


def assign_face(conn, face_id, person_id):
    """You say: this face is <person>. Also becomes a reference for that person."""
    f = conn.execute("SELECT * FROM faces WHERE id=?", (face_id,)).fetchone()
    if not f:
        return
    conn.execute("UPDATE faces SET person_id=NULL, score=NULL, margin=NULL "
                 "WHERE image_id=? AND person_id=? AND id!=? AND status='auto'",
                 (f["image_id"], person_id, face_id))
    conn.execute("UPDATE faces SET person_id=?, score=1.0, margin=1.0, status='manual' WHERE id=?",
                 (person_id, face_id))
    conn.execute("DELETE FROM prototypes WHERE face_id=? AND origin='manual'", (face_id,))
    conn.execute("INSERT INTO prototypes(person_id,embedding,origin,face_id,quality) VALUES(?,?,?,?,?)",
                 (person_id, f["embedding"], "manual", face_id, f["det_score"]))
    dbm.mark_dirty(conn)


def clear_face(conn, face_id):
    """You say: this face is nobody I track (stays unassigned, never auto-matched)."""
    conn.execute("DELETE FROM prototypes WHERE face_id=? AND origin='manual'", (face_id,))
    conn.execute("UPDATE faces SET person_id=NULL, score=NULL, margin=NULL, status='manual' WHERE id=?",
                 (face_id,))
    dbm.mark_dirty(conn)


def reset_face(conn, face_id):
    """Undo your decision; the algorithm decides again on next re-match."""
    conn.execute("DELETE FROM prototypes WHERE face_id=? AND origin='manual'", (face_id,))
    conn.execute("UPDATE faces SET person_id=NULL, score=NULL, margin=NULL, status='auto' WHERE id=?",
                 (face_id,))
    dbm.mark_dirty(conn)


# =============================================================================
# matching
# =============================================================================
def _load_prototypes(conn):
    rows = conn.execute("SELECT person_id, embedding FROM prototypes ORDER BY person_id").fetchall()
    if not rows:
        return np.zeros(0, np.int64), np.zeros((0, 512), np.float32)
    owners = np.array([r["person_id"] for r in rows], dtype=np.int64)
    P = np.vstack([dbm.blob_emb(r["embedding"]) for r in rows]).astype(np.float32)
    return owners, P


def score_faces(E, P, owners, k):
    """Similarity of every face to every person: mean of that person's top-k prototype sims.
    -> (person_ids[u], scores[n, u])"""
    uniq, start = np.unique(owners, return_index=True)
    stop = np.append(start[1:], len(owners))
    S = E @ P.T
    out = np.empty((E.shape[0], len(uniq)), dtype=np.float32)
    for j, (a, b) in enumerate(zip(start, stop)):
        sub = S[:, a:b]
        kk = min(k, b - a)
        if kk <= 1:
            out[:, j] = sub.max(axis=1)
        else:
            out[:, j] = np.partition(sub, -kk, axis=1)[:, -kk:].mean(axis=1)
    return uniq, out


def _centroid_sums(E, labels, k):
    valid = np.nonzero(labels >= 0)[0]
    sums = np.zeros((k, E.shape[1]), np.float32)
    if len(valid) == 0:
        return sums
    ordr = valid[np.argsort(labels[valid], kind="stable")]
    uniq, start = np.unique(labels[ordr], return_index=True)
    sums[uniq] = np.add.reduceat(E[ordr], start, axis=0)
    return sums


def _unit(M):
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)


def cluster_embeddings(E, quality, thr, merge_thr, min_size, batch=512):
    """Cluster unit vectors without an n x n matrix.
    1) leader clustering (best quality first)  2) two re-assignment passes
    3) merge clusters whose centres are very similar  4) drop tiny clusters.
    -> labels array (-1 = not in any kept cluster)."""
    n, d = E.shape
    order = np.argsort(-quality)
    cap = 256
    C = np.zeros((cap, d), np.float32)
    S = np.zeros((cap, d), np.float32)
    k = 0
    labels = np.full(n, -1, np.int64)
    for b0 in range(0, n, batch):
        idx = order[b0:b0 + batch]
        Eb = E[idx]
        old_k = k
        sims_old = Eb @ C[:old_k].T if old_k else None
        for t, i in enumerate(idx):
            e = Eb[t]
            best, j = -1.0, -1
            if old_k:
                j0 = int(sims_old[t].argmax())
                best, j = float(sims_old[t, j0]), j0
            if k > old_k:
                s2 = C[old_k:k] @ e
                j2 = int(s2.argmax())
                if s2[j2] > best:
                    best, j = float(s2[j2]), old_k + j2
            if j >= 0 and best >= thr:
                S[j] += e
                C[j] = S[j] / (np.linalg.norm(S[j]) + 1e-9)
                labels[i] = j
            else:
                if k == cap:
                    cap *= 2
                    C = np.vstack([C, np.zeros_like(C)])
                    S = np.vstack([S, np.zeros_like(S)])
                S[k] = e
                C[k] = e
                labels[i] = k
                k += 1

    for _ in range(2):  # re-assign everything to the centres of non-singleton clusters
        sums = _centroid_sums(E, labels, k)
        cnt = np.bincount(labels[labels >= 0], minlength=k)
        keep = np.nonzero(cnt >= 2)[0]
        if len(keep) == 0:
            return np.full(n, -1, np.int64)
        Ck = _unit(sums[keep])
        newlab = np.full(n, -1, np.int64)
        for a in range(0, n, 4096):
            sims = E[a:a + 4096] @ Ck.T
            j = sims.argmax(axis=1)
            ok = sims[np.arange(len(j)), j] >= thr
            newlab[a:a + 4096] = np.where(ok, keep[j], -1)
        labels = newlab

    sums = _centroid_sums(E, labels, k)
    cnt = np.bincount(labels[labels >= 0], minlength=k)
    keep = np.nonzero(cnt >= 2)[0]
    if len(keep) == 0:
        return np.full(n, -1, np.int64)
    Ck = _unit(sums[keep])
    parent = list(range(len(keep)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a in range(0, len(keep), 2000):
        sim = Ck[a:a + 2000] @ Ck.T
        ii, jj = np.nonzero(sim >= merge_thr)
        for x, y in zip(ii + a, jj):
            if x < y:
                parent[find(int(y))] = find(int(x))
    remap = {int(c): find(i) for i, c in enumerate(keep)}
    final = np.full(n, -1, np.int64)
    for i in range(n):
        if labels[i] >= 0:
            final[i] = remap.get(int(labels[i]), -1)
    valid = final >= 0
    if valid.any():
        sizes = np.bincount(final[valid], minlength=len(keep))
        small = np.nonzero(sizes < min_size)[0]
        final[np.isin(final, small)] = -1
    return final


def pick_prototypes(Ec, n_max=20):
    """Representative + diverse faces of a cluster (farthest-point among the closest 75%)."""
    c = Ec.mean(axis=0)
    c /= (np.linalg.norm(c) + 1e-9)
    sim = Ec @ c
    pool = np.argsort(-sim)[:max(3, int(len(Ec) * 0.75))]
    chosen = [int(pool[0])]
    maxsim = Ec[pool] @ Ec[chosen[0]]
    while len(chosen) < min(n_max, len(pool)):
        nxt = int(pool[int(np.argmin(maxsim))])
        if nxt in chosen:
            break
        chosen.append(nxt)
        maxsim = np.maximum(maxsim, Ec[pool] @ Ec[nxt])
    return chosen


def rematch(conn, ctl=None):
    """Recompute every non-manual assignment, then discover new people. Returns stats."""
    ctl = ctl or Control()
    s = config.load_settings()
    thr, k = float(s["match_threshold"]), int(s["top_k"])
    min_px, min_det = float(s["min_face_px"]), float(s["min_det_score"])
    stats = dict(faces=0, matched=0, new_people=0, unassigned=0)

    ctl.progress(phase="Matching faces", message="Loading embeddings…", total=0, done=0)
    rows = conn.execute("SELECT id,image_id,face_px,det_score,embedding,status,person_id FROM faces").fetchall()
    n = len(rows)
    stats["faces"] = n
    if n == 0:
        dbm.set_meta(conn, "dirty", "0")
        return stats
    E = np.vstack([dbm.blob_emb(r["embedding"]) for r in rows]).astype(np.float32)
    fid = np.array([r["id"] for r in rows])
    img = np.array([r["image_id"] for r in rows])
    px = np.array([r["face_px"] or 0 for r in rows], dtype=np.float32)
    det = np.array([r["det_score"] or 0 for r in rows], dtype=np.float32)
    status = np.array([r["status"] for r in rows])
    elig = (status == "auto") & (px >= min_px) & (det >= min_det)

    used = {(int(img[i]), rows[i]["person_id"]) for i in range(n)
            if status[i] == "manual" and rows[i]["person_id"] is not None}

    assigned = {}  # row index -> (person_id, score, margin)
    owners, P = _load_prototypes(conn)
    if len(P) and elig.any():
        elig_idx = np.nonzero(elig)[0]
        cands = []
        for c0 in range(0, len(elig_idx), 4096):
            sel = elig_idx[c0:c0 + 4096]
            uniq, sc = score_faces(E[sel], P, owners, k)
            top = np.argsort(-sc, axis=1)[:, :3]
            best = sc[np.arange(len(sel)), top[:, 0]]
            for r in np.nonzero(best >= thr)[0]:
                for rank in range(top.shape[1]):
                    j = top[r, rank]
                    v = float(sc[r, j])
                    if v < thr:
                        break
                    other = float(sc[r, top[r, 0]]) if rank > 0 else (
                        float(sc[r, top[r, 1]]) if sc.shape[1] > 1 else 0.0)
                    cands.append((v, int(sel[r]), int(uniq[j]), v - other))
            ctl.progress(done=min(c0 + 4096, len(elig_idx)), total=len(elig_idx))
        cands.sort(key=lambda t: -t[0])
        for v, ri, pid, mg in cands:
            key = (int(img[ri]), pid)
            if ri in assigned or key in used:
                continue
            assigned[ri] = (pid, v, mg)
            used.add(key)

    # ---- automatic discovery of unknown people --------------------------------
    new_people = 0
    new_assign = {}
    if s.get("auto_discover", True):
        ctl.progress(phase="Discovering people", message="Clustering unknown faces…")
        cmin_px = max(min_px, float(s["cluster_min_face_px"]))
        left = np.array([i for i in range(n)
                         if elig[i] and i not in assigned and px[i] >= cmin_px and det[i] >= 0.65], dtype=np.int64)
        if len(left) >= int(s["min_cluster_size"]):
            quality = px[left] * det[left]
            labels = cluster_embeddings(E[left], quality, float(s["cluster_threshold"]),
                                        float(s["merge_threshold"]), int(s["min_cluster_size"]))
            groups = {}
            for li, lab in enumerate(labels):
                if lab >= 0:
                    groups.setdefault(int(lab), []).append(int(left[li]))
            ordered = sorted(groups.values(), key=lambda g: -len(g))
            for members in ordered:
                members.sort(key=lambda i: -(px[i] * det[i]))
                seen_img, keep = set(), []
                for i in members:                       # one face per photo per person
                    if int(img[i]) not in seen_img:
                        seen_img.add(int(img[i]))
                        keep.append(i)
                if len(keep) < int(s["min_cluster_size"]):
                    continue
                Ec = E[keep]
                cen = Ec.mean(axis=0)
                cen /= (np.linalg.norm(cen) + 1e-9)
                pid = dbm.get_or_create_person(conn, dbm.next_auto_name(conn), is_auto=1)
                for pi in pick_prototypes(Ec):
                    conn.execute("INSERT INTO prototypes(person_id,embedding,origin,quality) VALUES(?,?,?,?)",
                                 (pid, dbm.emb_blob(Ec[pi]), "cluster", float(px[keep[pi]] * det[keep[pi]])))
                sims = Ec @ cen
                for i, sv in zip(keep, sims):
                    new_assign[i] = (pid, float(sv), 0.0)
                new_people += 1

    # ---- write results ----------------------------------------------------------
    ctl.progress(phase="Saving results", message="")
    conn.execute("UPDATE faces SET person_id=NULL, score=NULL, margin=NULL WHERE status='auto'")
    final = {**assigned, **new_assign}
    conn.executemany("UPDATE faces SET person_id=?, score=?, margin=? WHERE id=?",
                     [(pid, sv, mg, int(fid[ri])) for ri, (pid, sv, mg) in final.items()])
    conn.execute("DELETE FROM people WHERE is_auto=1 AND id NOT IN "
                 "(SELECT DISTINCT person_id FROM faces WHERE person_id IS NOT NULL)")
    dbm.set_meta(conn, "dirty", "0")
    stats.update(matched=len(assigned), new_people=new_people,
                 unassigned=int(elig.sum()) - len(final))
    return stats


# =============================================================================
# scanning
# =============================================================================
def discover(roots, s, ctl):
    skip = {d.lower() for d in s["skip_dirs"]}
    data_dir = os.path.abspath(config.DATA_DIR)
    people_dir = os.path.abspath(os.path.expanduser(s["people_dir"]))
    min_size = int(s["min_file_kb"]) * 1024
    found = {}
    for root in roots:
        for dp, dn, fn in os.walk(root, onerror=lambda e: None):
            dn[:] = [d for d in dn if d.lower() not in skip
                     and os.path.abspath(os.path.join(dp, d)) not in (data_dir, people_dir)]
            for f in fn:
                if os.path.splitext(f)[1].lower() not in config.exts():
                    continue
                p = os.path.join(dp, f)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                if st.st_size >= min_size:
                    found[os.path.abspath(p)] = (st.st_mtime, st.st_size)
            ctl.progress(message="%d photos found…" % len(found))
            if ctl.cancelled():
                return found
    return found


def _under(path, root):
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:          # different drives on Windows
        return False


def run_scan(ctl, force=False):
    s = config.load_settings()
    roots = [os.path.abspath(os.path.expanduser(r)) for r in s["source_dirs"] if os.path.isdir(os.path.expanduser(r))]
    if not roots:
        raise RuntimeError("No existing source folder is configured. Open Settings and add one.")
    st = dict(new=0, faces=0, errors=0, removed=0)
    with dbm.db() as conn:
        ctl.progress(phase="Reading reference photos", total=0, done=0, message="")
        sync_people_folder(conn, ctl)
        conn.commit()
        if force:
            conn.execute("DELETE FROM images")
            conn.commit()
        ctl.progress(phase="Finding photos", message="")
        found = discover(roots, s, ctl)
        if ctl.cancelled():
            return "Cancelled while listing files (nothing was changed)."

        known = {r["path"]: r for r in conn.execute("SELECT id,path,mtime,size FROM images")}
        for p, r in known.items():                                   # deleted from disk
            if p not in found and any(_under(p, rt) for rt in roots):
                conn.execute("DELETE FROM images WHERE id=?", (r["id"],))
                st["removed"] += 1
        todo = sorted(p for p, (m, sz) in found.items()
                      if p not in known or abs(known[p]["mtime"] - m) > 1 or known[p]["size"] != sz)
        conn.commit()

        ctl.progress(phase="Detecting faces", total=len(todo), done=0, message="")
        workers = max(1, int(s["workers"]))
        max_side, min_side = int(s["max_image_side"]), int(s["min_image_side"])
        model = get_model() if todo else None

        def load(p):
            try:
                return p, load_for_detection(p, max_side), None
            except Exception as e:
                return p, None, "%s: %s" % (type(e).__name__, e)

        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            it = iter(todo)
            pending = deque()
            for _ in range(workers * 3):
                nxt = next(it, None)
                if nxt is None:
                    break
                pending.append(ex.submit(load, nxt))
            while pending:
                p, loaded, err = pending.popleft().result()
                nxt = next(it, None)
                if nxt is not None:
                    pending.append(ex.submit(load, nxt))
                if ctl.cancelled():
                    for f in pending:
                        f.cancel()
                    break
                m, sz = found[p]
                if p in known:
                    conn.execute("DELETE FROM images WHERE id=?", (known[p]["id"],))
                dets, ow, oh = [], 0, 0
                if loaded is not None:
                    arr, ow, oh = loaded
                    if min(ow, oh) >= min_side:
                        try:
                            dets = detect(model, arr)
                        except Exception as e:
                            err = "%s: %s" % (type(e).__name__, e)
                cur = conn.execute(
                    "INSERT INTO images(path,mtime,size,width,height,n_faces,scanned_at,error) "
                    "VALUES(?,?,?,?,?,?,?,?)", (p, m, sz, ow, oh, len(dets), time.time(), err))
                conn.executemany(
                    "INSERT INTO faces(image_id,x1,y1,x2,y2,face_px,det_score,embedding) VALUES(?,?,?,?,?,?,?,?)",
                    [(cur.lastrowid, d["x1"], d["y1"], d["x2"], d["y2"], d["face_px"], d["det"],
                      dbm.emb_blob(d["emb"])) for d in dets])
                st["new"] += 1
                st["faces"] += len(dets)
                st["errors"] += 1 if err else 0
                done += 1
                if done % 5 == 0:
                    ctl.progress(done=done, message=os.path.basename(p))
                if done % 25 == 0:
                    conn.commit()
        conn.commit()
        ctl.progress(done=done)
        if st["new"] or st["removed"]:
            dbm.mark_dirty(conn)
        conn.commit()

        if ctl.cancelled():
            return "Cancelled after %d photos. Press Re-match to apply what was scanned." % done
        r = rematch(conn, ctl) if (dbm.is_dirty(conn) or force) else None
    msg = "%d new/changed photos scanned, %d faces found" % (st["new"], st["faces"])
    if st["errors"]:
        msg += ", %d unreadable" % st["errors"]
    if st["removed"]:
        msg += ", %d removed from index" % st["removed"]
    if r:
        msg += ". Matched %d faces; %d new people discovered." % (r["matched"], r["new_people"])
    return msg


def run_rematch(ctl):
    with dbm.db() as conn:
        r = rematch(conn, ctl)
    return "Matched %d of %d faces; %d new people discovered." % (r["matched"], r["faces"], r["new_people"])


def run_sync(ctl):
    with dbm.db() as conn:
        ctl.progress(phase="Reading reference photos", message="")
        rep = sync_people_folder(conn, ctl)
        conn.commit()
        r = rematch(conn, ctl)
    return "%d people folders, %d reference photos (re)indexed. Matched %d faces." % (
        rep["people"], rep["added"], r["matched"])
