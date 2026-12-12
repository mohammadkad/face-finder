"""Face Finder - local Flask app.  Run:  python app.py --source "D:\\Photos" """
import argparse
import csv
import io
import logging
import os
import platform
import shutil
import subprocess
import webbrowser
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from flask import (Flask, Response, abort, flash, jsonify, redirect, render_template,
                   request, send_file, url_for)

import config
import db as dbm
import engine
import imaging
import jobs
import queries

app = Flask(__name__)
app.secret_key = os.urandom(16)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024
PER_PAGE = 48


# ------------------------------------------------------------------ helpers
LOOPBACK_ONLY = True


@app.before_request
def _guard():
    """Local tool: refuse DNS-rebinding hosts and cross-site POSTs."""
    host = request.host.rsplit(":", 1)[0].strip("[]") if not request.host.endswith("]") else request.host.strip("[]")
    if LOOPBACK_ONLY and host not in ("127.0.0.1", "localhost", "::1"):
        abort(400)
    if request.method == "POST":
        origin = request.headers.get("Origin")
        if origin and urlparse(origin).netloc != request.host:
            abort(403)


@app.template_filter("dt")
def _dt(ts):
    try:
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
    except Exception:
        return ""


@app.template_filter("pct")
def _pct(v):
    return "" if v is None else "%d%%" % round(float(v) * 100)


@app.template_global()
def page_url(page):
    args = request.args.to_dict(flat=False)
    args["page"] = [page]
    return url_for(request.endpoint, **dict(request.view_args or {}), **args)


@app.context_processor
def _globals():
    with dbm.db() as c:
        dirty = dbm.is_dirty(c)
        names = queries.people_names(c)
    s = config.load_settings()
    return dict(dirty=dirty, job=jobs.snapshot(), all_names=names, S=s)


def _back(default="index"):
    return redirect(request.form.get("next") or request.referrer or url_for(default))


def _page():
    try:
        return max(1, int(request.args.get("page", 1)))
    except ValueError:
        return 1


def _pages(total, per_page=PER_PAGE):
    return max(1, (total + per_page - 1) // per_page)


def _image_row(c, image_id):
    row = c.execute("SELECT * FROM images WHERE id=?", (image_id,)).fetchone()
    if not row:
        abort(404)
    return row


def _attach_faces(c, rows):
    faces = queries.image_faces(c, [r["id"] for r in rows])
    thr = float(config.load_settings()["match_threshold"])
    return [dict(row=r, faces=faces[r["id"]], thr=thr) for r in rows]


# ------------------------------------------------------------------ dashboard / jobs
@app.route("/")
def index():
    with dbm.db() as c:
        return render_template("index.html", stats=queries.stats(c), errors=queries.recent_errors(c))


@app.route("/api/status")
def api_status():
    with dbm.db() as c:
        st = queries.stats(c)
        dirty = dbm.is_dirty(c)
    return jsonify(job=jobs.snapshot(), stats=st, dirty=dirty)


@app.post("/job/<kind>")
def start_job(kind):
    if kind not in ("scan", "force", "rematch", "sync"):
        abort(404)
    if kind in ("scan", "force") and not config.load_settings()["source_dirs"]:
        flash("Add at least one source folder first.", "warn")
        return redirect(url_for("settings"))
    if not jobs.start(kind):
        flash("Another job is still running.", "warn")
    return _back()


@app.post("/job/cancel")
def cancel_job():
    jobs.cancel()
    return _back()


# ------------------------------------------------------------------ people
@app.route("/people")
def people():
    with dbm.db() as c:
        named = queries.people_list(c, "named")
        auto = queries.people_list(c, "auto")
    return render_template("people.html", named=named, auto=auto)


@app.post("/people/new")
def people_new():
    name = request.form.get("name", "").strip()
    if not name:
        flash("Please type a name.", "warn")
        return redirect(url_for("people"))
    files = request.files.getlist("photos")
    with dbm.db() as c:
        pid = dbm.get_or_create_person(c, name, is_auto=0)
        saved, rep = engine.add_reference_files(c, name, files)
        dbm.mark_dirty(c)
    flash("%s: %d photo(s) added." % (name, saved), "ok")
    for p in rep.get("problems", [])[:5]:
        flash(p, "warn")
    if saved and jobs.start("rematch"):
        flash("Re-matching started in the background.", "ok")
    return redirect(url_for("person", pid=pid))


@app.route("/person/<int:pid>")
def person(pid):
    with dbm.db() as c:
        p = c.execute("SELECT * FROM people WHERE id=?", (pid,)).fetchone()
        if not p:
            abort(404)
        page = _page()
        minscore = float(request.args.get("min", 0) or 0)
        rows, total = queries.search_images(c, [pid], "any", False, minscore, request.args.get("sort", "date"),
                                            page, PER_PAGE)
        cards = _attach_faces(c, rows)
        refs = queries.reference_files(c, pid)
        others = c.execute("SELECT id,name FROM people WHERE id!=? ORDER BY name COLLATE NOCASE", (pid,)).fetchall()
    return render_template("person.html", p=p, cards=cards, total=total, page=page, pages=_pages(total),
                           refs=refs, others=others, minscore=minscore, sort=request.args.get("sort", "date"))


@app.post("/person/<int:pid>/rename")
def person_rename(pid):
    with dbm.db() as c:
        new_id, how = engine.rename_person(c, pid, request.form.get("name", ""))
    flash({"merged": "Merged into the existing person with that name.", "renamed": "Renamed.",
           "empty": "Name is empty."}[how], "ok" if how != "empty" else "warn")
    return redirect(url_for("person", pid=new_id))


@app.post("/person/<int:pid>/merge")
def person_merge(pid):
    target = int(request.form.get("target", 0) or 0)
    with dbm.db() as c:
        if c.execute("SELECT 1 FROM people WHERE id=?", (target,)).fetchone():
            engine.merge_people(c, pid, target)
            flash("Merged.", "ok")
            return redirect(url_for("person", pid=target))
    flash("Choose who to merge into.", "warn")
    return redirect(url_for("person", pid=pid))


@app.post("/person/<int:pid>/delete")
def person_delete(pid):
    with dbm.db() as c:
        engine.delete_person(c, pid)
    flash("Person removed. Their reference folder was renamed to _deleted_<name>.", "ok")
    return redirect(url_for("people"))


@app.post("/person/<int:pid>/upload")
def person_upload(pid):
    with dbm.db() as c:
        p = c.execute("SELECT * FROM people WHERE id=?", (pid,)).fetchone()
        if not p:
            abort(404)
        saved, rep = engine.add_reference_files(c, p["name"], request.files.getlist("photos"))
        dbm.mark_dirty(c)
    flash("%d reference photo(s) added." % saved, "ok")
    for msg in rep.get("problems", [])[:5]:
        flash(msg, "warn")
    if saved:
        jobs.start("rematch")
    return redirect(url_for("person", pid=pid))


@app.post("/ref/<int:rid>/delete")
def ref_delete(rid):
    s = config.load_settings()
    with dbm.db() as c:
        r = c.execute("SELECT * FROM ref_files WHERE id=?", (rid,)).fetchone()
        if not r:
            abort(404)
        src = Path(r["path"])
        trash = Path(s["people_dir"]) / "_removed"
        trash.mkdir(parents=True, exist_ok=True)
        try:
            if src.exists():
                shutil.move(str(src), str(trash / ("%d_%s" % (rid, src.name))))
        except OSError:
            pass
        c.execute("DELETE FROM ref_files WHERE id=?", (rid,))
        dbm.mark_dirty(c)
        pid = r["person_id"]
    flash("Reference photo removed (moved to people/_removed).", "ok")
    return redirect(url_for("person", pid=pid))


# ------------------------------------------------------------------ search / export
def _search_args():
    ids = [int(x) for x in request.args.getlist("p") if x.isdigit()]
    return dict(ids=ids, mode=request.args.get("mode", "any"), only=bool(request.args.get("only")),
                minscore=float(request.args.get("min", 0) or 0), sort=request.args.get("sort", "date"))


@app.route("/search")
def search():
    a = _search_args()
    page = _page()
    cards, total = [], 0
    with dbm.db() as c:
        plist = queries.people_list(c)
        if a["ids"]:
            rows, total = queries.search_images(c, a["ids"], a["mode"], a["only"], a["minscore"],
                                                a["sort"], page, PER_PAGE)
            cards = _attach_faces(c, rows)
    return render_template("search.html", plist=plist, a=a, cards=cards, total=total,
                           page=page, pages=_pages(total), searched=bool(a["ids"]))


def _export_rows(a):
    with dbm.db() as c:
        rows, _ = queries.search_images(c, a["ids"], a["mode"], a["only"], a["minscore"], a["sort"], 1, None)
        faces = queries.image_faces(c, [r["id"] for r in rows])
    out = []
    for r in rows:
        names = sorted({f["name"] for f in faces[r["id"]] if f["name"]})
        out.append((r, names))
    return out


@app.route("/export.csv")
def export_csv():
    a = _search_args()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["path", "people_in_photo", "best_score", "date"])
    for r, names in _export_rows(a):
        w.writerow([r["path"], "; ".join(names), round(r["best"] or 0, 3), _dt(r["mtime"])])
    return Response("\ufeff" + buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=face_search.csv"})


@app.post("/export/copy")
def export_copy():
    a = _search_args()
    dest = request.form.get("dest", "").strip().strip('"')
    if not dest:
        flash("Type a destination folder.", "warn")
        return _back("search")
    per_person = bool(request.form.get("per_person"))
    sel = set(a["ids"])
    with dbm.db() as c:
        id_name = {r["id"]: r["name"] for r in c.execute("SELECT id,name FROM people")}
    copied = 0
    for r, names in _export_rows(a):
        folders = [dest]
        if per_person:
            with dbm.db() as c:
                pids = {f["person_id"] for f in queries.image_faces(c, [r["id"]])[r["id"]]
                        if f["person_id"] in sel}
            folders = [os.path.join(dest, engine.safe_name(id_name[p])) for p in pids] or [dest]
        for fol in folders:
            os.makedirs(fol, exist_ok=True)
            base, ext = os.path.splitext(os.path.basename(r["path"]))
            target, i = os.path.join(fol, base + ext), 1
            while os.path.exists(target):
                target = os.path.join(fol, "%s_%d%s" % (base, i, ext))
                i += 1
            try:
                shutil.copy2(r["path"], target)
                copied += 1
            except OSError:
                pass
    flash("Copied %d file(s) to %s" % (copied, dest), "ok")
    return _back("search")


# ------------------------------------------------------------------ photo + faces
@app.route("/photo/<int:image_id>")
def photo(image_id):
    with dbm.db() as c:
        im = _image_row(c, image_id)
        faces = queries.image_faces(c, [image_id])[image_id]
    return render_template("photo.html", im=im, faces=faces, thr=float(config.load_settings()["match_threshold"]),
                           exists=os.path.exists(im["path"]))


@app.post("/face/<int:fid>/assign")
def face_assign(fid):
    name = request.form.get("name", "").strip()
    if not name:
        flash("Type or choose a name.", "warn")
        return _back()
    with dbm.db() as c:
        pid = dbm.get_or_create_person(c, name, is_auto=0)
        engine.assign_face(c, fid, pid)
    flash("Saved: this face is %s. Press Re-match to apply it to other photos." % name, "ok")
    return _back()


@app.post("/face/<int:fid>/clear")
def face_clear(fid):
    with dbm.db() as c:
        engine.clear_face(c, fid)
    flash("Face marked as nobody you track.", "ok")
    return _back()


@app.post("/face/<int:fid>/reset")
def face_reset(fid):
    with dbm.db() as c:
        engine.reset_face(c, fid)
    flash("Back to automatic.", "ok")
    return _back()


@app.route("/unknown")
def unknown():
    page = _page()
    with dbm.db() as c:
        rows, total = queries.unknown_faces(c, page, 60)
    return render_template("unknown.html", faces=rows, total=total, page=page, pages=_pages(total, 60))


@app.post("/image/<int:image_id>/reveal")
def reveal(image_id):
    with dbm.db() as c:
        path = _image_row(c, image_id)["path"]
    try:
        system = platform.system()
        if system == "Windows":
            subprocess.Popen(["explorer", "/select," + os.path.normpath(path)])
        elif system == "Darwin":
            subprocess.Popen(["open", "-R", path])
        else:
            subprocess.Popen(["xdg-open", os.path.dirname(path)])
    except Exception as e:
        flash("Could not open the folder: %s" % e, "warn")
    return ("", 204)


# ------------------------------------------------------------------ media (always by id, never raw paths)
@app.route("/media/<int:image_id>/thumb")
def media_thumb(image_id):
    with dbm.db() as c:
        row = _image_row(c, image_id)
    out = config.THUMB_DIR / ("%d_%d_t.jpg" % (image_id, int(row["mtime"])))
    if not out.exists():
        try:
            imaging.render_jpeg(row["path"], out, 360, 82)
        except Exception:
            abort(404)
    return send_file(out, mimetype="image/jpeg", max_age=86400)


@app.route("/media/<int:image_id>/view")
def media_view(image_id):
    with dbm.db() as c:
        row = _image_row(c, image_id)
    out = config.THUMB_DIR / ("%d_%d_v.jpg" % (image_id, int(row["mtime"])))
    if not out.exists():
        try:
            imaging.render_jpeg(row["path"], out, 1800, 88)
        except Exception:
            abort(404)
    return send_file(out, mimetype="image/jpeg", max_age=86400)


@app.route("/media/<int:image_id>/original")
def media_original(image_id):
    with dbm.db() as c:
        row = _image_row(c, image_id)
    if not os.path.exists(row["path"]):
        abort(404)
    return send_file(row["path"], as_attachment=True)


@app.route("/media/face/<int:fid>")
def media_face(fid):
    with dbm.db() as c:
        f = c.execute("SELECT f.*, i.path, i.mtime FROM faces f JOIN images i ON i.id=f.image_id "
                      "WHERE f.id=?", (fid,)).fetchone()
    if not f:
        abort(404)
    out = config.FACE_DIR / ("%d_%d.jpg" % (fid, int(f["mtime"])))
    if not out.exists():
        try:
            imaging.face_crop(f["path"], (f["x1"], f["y1"], f["x2"], f["y2"]), out)
        except Exception:
            abort(404)
    return send_file(out, mimetype="image/jpeg", max_age=86400)


@app.route("/media/ref/<int:rid>")
def media_ref(rid):
    with dbm.db() as c:
        r = c.execute("SELECT * FROM ref_files WHERE id=?", (rid,)).fetchone()
    if not r or not os.path.exists(r["path"]):
        abort(404)
    out = config.THUMB_DIR / ("ref_%d_%d.jpg" % (rid, int(r["mtime"])))
    if not out.exists():
        try:
            imaging.render_jpeg(r["path"], out, 360, 82)
        except Exception:
            abort(404)
    return send_file(out, mimetype="image/jpeg", max_age=86400)


# ------------------------------------------------------------------ settings
NUMERIC = {  # key: (type, min, max)
    "match_threshold": (float, 0.1, 0.9), "top_k": (int, 1, 10), "ambiguity_margin": (float, 0.0, 0.5),
    "min_face_px": (int, 10, 400), "min_det_score": (float, 0.3, 0.99),
    "cluster_threshold": (float, 0.2, 0.9), "merge_threshold": (float, 0.3, 0.95),
    "min_cluster_size": (int, 2, 50), "cluster_min_face_px": (int, 20, 400),
    "det_size": (int, 320, 2048), "max_image_side": (int, 640, 6000), "min_image_side": (int, 32, 2000),
    "min_file_kb": (int, 0, 5000), "workers": (int, 1, 32),
}


@app.route("/settings", methods=["GET", "POST"])
def settings():
    s = config.load_settings()
    if request.method == "POST":
        f = request.form
        s["source_dirs"] = [l.strip().strip('"') for l in f.get("source_dirs", "").splitlines() if l.strip()]
        s["skip_dirs"] = [l.strip() for l in f.get("skip_dirs", "").splitlines() if l.strip()]
        s["people_dir"] = f.get("people_dir", "").strip().strip('"') or s["people_dir"]
        s["model_name"] = f.get("model_name", s["model_name"])
        s["use_gpu"] = f.get("use_gpu", s["use_gpu"])
        s["auto_discover"] = bool(f.get("auto_discover"))
        for k, (typ, lo, hi) in NUMERIC.items():
            try:
                s[k] = min(hi, max(lo, typ(f.get(k, s[k]))))
            except (TypeError, ValueError):
                pass
        config.save_settings(s)
        engine.reset_model()
        with dbm.db() as c:
            dbm.mark_dirty(c)
        bad = [d for d in s["source_dirs"] if not os.path.isdir(os.path.expanduser(d))]
        flash("Settings saved." + (" Folder not found: " + ", ".join(bad) if bad else ""), "warn" if bad else "ok")
        return redirect(url_for("settings"))
    return render_template("settings.html", s=s)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Face Finder")
    ap.add_argument("--source", nargs="*", help="folder(s) to scan (saved to settings)")
    ap.add_argument("--people", help="reference folder (people/<Name>/photos)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    global LOOPBACK_ONLY
    LOOPBACK_ONLY = args.host in ("127.0.0.1", "localhost", "::1")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    class _Quiet(logging.Filter):          # hide the progress-bar polling from the console
        def filter(self, record):
            return "/api/status" not in record.getMessage()
    logging.getLogger("werkzeug").addFilter(_Quiet())
    config.ensure_dirs()
    dbm.init_db()
    s = config.load_settings()
    if args.source:
        s["source_dirs"] = [os.path.abspath(os.path.expanduser(x)) for x in args.source]
    if args.people:
        s["people_dir"] = os.path.abspath(os.path.expanduser(args.people))
    config.save_settings(s)
    Path(s["people_dir"]).mkdir(parents=True, exist_ok=True)

    url = "http://%s:%d" % (args.host, args.port)
    print("\n  Face Finder running at %s   (Ctrl+C to stop)\n" % url)
    if not args.no_browser:
        webbrowser.open(url)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
