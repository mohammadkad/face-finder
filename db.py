"""SQLite storage: photos, faces (with embeddings), people, reference photos."""
import re
import sqlite3
import time
from contextlib import contextmanager

import numpy as np

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE IF NOT EXISTS images(
  id INTEGER PRIMARY KEY,
  path TEXT UNIQUE NOT NULL,
  mtime REAL, size INTEGER, width INTEGER, height INTEGER,
  n_faces INTEGER DEFAULT 0, scanned_at REAL, error TEXT
);

CREATE TABLE IF NOT EXISTS people(
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE COLLATE NOCASE,
  is_auto INTEGER NOT NULL DEFAULT 0,
  created_at REAL
);

-- status: 'auto'   = decided by the algorithm (recomputed on every re-match)
--         'manual' = decided by you (never overwritten; person_id NULL = "nobody")
CREATE TABLE IF NOT EXISTS faces(
  id INTEGER PRIMARY KEY,
  image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  x1 REAL, y1 REAL, x2 REAL, y2 REAL,          -- normalised 0..1
  face_px REAL, det_score REAL,
  embedding BLOB NOT NULL,
  person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
  score REAL, margin REAL,
  status TEXT NOT NULL DEFAULT 'auto'
);
CREATE INDEX IF NOT EXISTS ix_faces_image  ON faces(image_id);
CREATE INDEX IF NOT EXISTS ix_faces_person ON faces(person_id);

CREATE TABLE IF NOT EXISTS ref_files(
  id INTEGER PRIMARY KEY,
  person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
  path TEXT UNIQUE NOT NULL, mtime REAL, size INTEGER,
  n_faces INTEGER, status TEXT                  -- ok | multi | no_face | error
);

-- What a person "looks like": origin = ref (folder photo) | cluster | manual
CREATE TABLE IF NOT EXISTS prototypes(
  id INTEGER PRIMARY KEY,
  person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
  embedding BLOB NOT NULL,
  origin TEXT NOT NULL,
  ref_file_id INTEGER REFERENCES ref_files(id) ON DELETE CASCADE,
  face_id INTEGER, quality REAL
);
CREATE INDEX IF NOT EXISTS ix_proto_person ON prototypes(person_id);
"""


def connect():
    config.ensure_dirs()
    conn = sqlite3.connect(str(config.DB_PATH), timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


@contextmanager
def db():
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    conn = connect()
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()


# --- small helpers -----------------------------------------------------------
def emb_blob(v):
    return np.asarray(v, dtype=np.float32).tobytes()


def blob_emb(b):
    return np.frombuffer(b, dtype=np.float32)


def get_meta(conn, key, default=None):
    r = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return r["value"] if r else default


def set_meta(conn, key, value):
    conn.execute("INSERT INTO meta(key,value) VALUES(?,?) "
                 "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))


def mark_dirty(conn):
    set_meta(conn, "dirty", "1")


def is_dirty(conn):
    return get_meta(conn, "dirty", "0") == "1"


# --- people -------------------------------------------------------------------
def get_person_by_name(conn, name):
    return conn.execute("SELECT * FROM people WHERE name=? COLLATE NOCASE", (name,)).fetchone()


def get_or_create_person(conn, name, is_auto=0):
    name = name.strip()
    row = get_person_by_name(conn, name)
    if row:
        if row["is_auto"] and not is_auto:
            conn.execute("UPDATE people SET is_auto=0 WHERE id=?", (row["id"],))
        return row["id"]
    cur = conn.execute("INSERT INTO people(name,is_auto,created_at) VALUES(?,?,?)",
                       (name, int(is_auto), time.time()))
    return cur.lastrowid


def next_auto_name(conn):
    n = 0
    for r in conn.execute("SELECT name FROM people WHERE name LIKE 'Person %'"):
        m = re.fullmatch(r"Person (\d+)", r["name"])
        if m:
            n = max(n, int(m.group(1)))
    return f"Person {n + 1:03d}"
