"""Read-side SQL used by the web pages."""
import config


def stats(c):
    one = lambda q: c.execute(q).fetchone()[0]
    return dict(
        images=one("SELECT COUNT(*) FROM images"),
        with_faces=one("SELECT COUNT(*) FROM images WHERE n_faces>0"),
        faces=one("SELECT COUNT(*) FROM faces"),
        named=one("SELECT COUNT(*) FROM people WHERE is_auto=0"),
        auto=one("SELECT COUNT(*) FROM people WHERE is_auto=1"),
        matched=one("SELECT COUNT(*) FROM faces WHERE person_id IS NOT NULL"),
        unknown=unknown_count(c),
        errors=one("SELECT COUNT(*) FROM images WHERE error IS NOT NULL"),
        refs=one("SELECT COUNT(*) FROM ref_files"),
    )


def recent_errors(c, limit=15):
    return c.execute("SELECT path, error FROM images WHERE error IS NOT NULL "
                     "ORDER BY scanned_at DESC LIMIT ?", (limit,)).fetchall()


def people_list(c, kind="all"):
    where = {"all": "", "named": "WHERE p.is_auto=0", "auto": "WHERE p.is_auto=1"}[kind]
    return c.execute(f"""
      SELECT p.id, p.name, p.is_auto,
             COUNT(f.id) AS faces, COUNT(DISTINCT f.image_id) AS photos,
             (SELECT f2.id FROM faces f2 WHERE f2.person_id=p.id
                ORDER BY (f2.status='manual') DESC, f2.face_px*f2.det_score DESC LIMIT 1) AS cover_face,
             (SELECT r.id FROM ref_files r WHERE r.person_id=p.id AND r.status!='no_face'
                AND r.status!='error' ORDER BY r.id LIMIT 1) AS cover_ref,
             (SELECT COUNT(*) FROM ref_files r WHERE r.person_id=p.id) AS refs
      FROM people p LEFT JOIN faces f ON f.person_id=p.id
      {where}
      GROUP BY p.id ORDER BY p.is_auto, photos DESC, p.name COLLATE NOCASE""").fetchall()


def people_names(c):
    return [r["name"] for r in c.execute("SELECT name FROM people ORDER BY name COLLATE NOCASE")]


def unknown_count(c):
    s = config.load_settings()
    return c.execute("SELECT COUNT(*) FROM faces WHERE person_id IS NULL AND status='auto' "
                     "AND face_px>=? AND det_score>=?",
                     (s["min_face_px"], s["min_det_score"])).fetchone()[0]


def unknown_faces(c, page=1, per_page=60):
    s = config.load_settings()
    total = unknown_count(c)
    rows = c.execute("""SELECT f.id, f.image_id, f.face_px, f.det_score, i.path
                        FROM faces f JOIN images i ON i.id=f.image_id
                        WHERE f.person_id IS NULL AND f.status='auto' AND f.face_px>=? AND f.det_score>=?
                        ORDER BY f.face_px*f.det_score DESC LIMIT ? OFFSET ?""",
                     (s["min_face_px"], s["min_det_score"], per_page, (page - 1) * per_page)).fetchall()
    return rows, total


def image_faces(c, image_ids):
    """image_id -> list of face rows (with person name)."""
    out = {i: [] for i in image_ids}
    if not image_ids:
        return out
    ph = ",".join("?" * len(image_ids))
    for r in c.execute(f"""SELECT f.*, p.name FROM faces f LEFT JOIN people p ON p.id=f.person_id
                           WHERE f.image_id IN ({ph}) ORDER BY f.x1""", list(image_ids)):
        out[r["image_id"]].append(r)
    return out


def search_images(c, person_ids, mode="any", only=False, min_score=0.0, sort="date",
                  page=1, per_page=48):
    """Photos containing the selected people.
    mode 'any' = at least one of them, 'all' = every one of them in the same photo.
    only=True  = and no other *identified* person in the photo.
    per_page=None returns everything (exports)."""
    person_ids = [int(p) for p in person_ids]
    if not person_ids:
        return [], 0
    ph = ",".join("?" * len(person_ids))
    inner = (f"SELECT image_id AS id, MAX(score) AS best, COUNT(DISTINCT person_id) AS np "
             f"FROM faces WHERE person_id IN ({ph}) AND score>=? GROUP BY image_id")
    params = person_ids + [float(min_score)]
    if mode == "all":
        inner += " HAVING np=?"
        params.append(len(person_ids))
    sql = f"SELECT i.*, m.best FROM images i JOIN ({inner}) m ON m.id=i.id"
    if only:
        sql += (f" WHERE NOT EXISTS (SELECT 1 FROM faces g WHERE g.image_id=i.id "
                f"AND g.person_id IS NOT NULL AND g.person_id NOT IN ({ph}))")
        params += person_ids
    total = c.execute(f"SELECT COUNT(*) FROM ({sql})", params).fetchone()[0]
    order = {"date": "i.mtime DESC", "path": "i.path COLLATE NOCASE", "score": "m.best DESC"}.get(sort, "i.mtime DESC")
    sql += f" ORDER BY {order}"
    if per_page:
        sql += " LIMIT ? OFFSET ?"
        params += [per_page, (page - 1) * per_page]
    return c.execute(sql, params).fetchall(), total


def reference_files(c, person_id):
    return c.execute("SELECT * FROM ref_files WHERE person_id=? ORDER BY id", (person_id,)).fetchall()
