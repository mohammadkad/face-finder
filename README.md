# Face Finder

Find every photo of the people you care about on your hard drive.
Local, private, nothing is uploaded. Python + Flask + InsightFace.

## Why InsightFace
This project uses **InsightFace `buffalo_l`**
(SCRFD detector + ArcFace 512-d embeddings, ONNX). It is clearly more accurate (children, profile faces,
small faces, glasses), far easier to install on Windows (no CMake / Visual Studio), faster on CPU and
supports GPU.

## Install
```
python -m venv venv
venv\Scripts\activate          (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```
The first run downloads the model (~280 MB) to `~/.insightface`. Python 3.9–3.13 works.
NVIDIA GPU: `pip uninstall onnxruntime && pip install onnxruntime-gpu`.

## Run
```
python app.py --source "D:\Photos" "E:\Backup"
```
Open http://127.0.0.1:5000 (it opens by itself). `--source` is remembered; you can also set it in **Settings**.

## Workflow
1. **Dashboard → Scan photos.** All sub-folders are walked; every face is detected and stored in `data/faces.db`.
   Later scans only process new/changed files (resumable, and you can Stop anytime).
2. **Automatic people.** Unknown faces are grouped; every group with ≥ 3 photos becomes "Person 001 …".
   Open one, type a name → it becomes a named person. Typing an existing name merges the two.
3. **Manual people.** *People → Add a person*: name + 5–20 photos (or just create `people/<Name>/` and put photos in it,
   then **Sync reference photos**). Use varied angles/ages for the best recall.
4. **Search.** Tick one or more people.
   * *Any of them* – photos with at least one.
   * *All together* – photos where they appear in the same photo.
   * *Only them* – nobody else identified in the photo.
   Export as CSV or copy the photos into a folder (optionally one sub-folder per person).
5. **Fix mistakes.** Open a photo → every face has a box; type a name for any face, or "Not a tracked person".
   Your corrections are never overwritten and also improve the matching (press **Re-match**).

A photo with several people shows all of them; a person is counted once per photo.

## Tuning (Settings)
| symptom | change |
|---|---|
| wrong people matched | raise *Match threshold* (0.45–0.55) |
| known person missed | lower threshold (0.35), add more/varied reference photos, use detector size 1024+ |
| one person split in two groups | merge them on the person page |
| different people merged in a group | raise *Grouping strictness* |
| slow | `buffalo_s`, detector size 640, more loader threads, GPU |

Speed: roughly 3–8 photos/s on a modern CPU at detector size 800 (≈ 10k photos in 30–60 min), once.

## Files
`app.py` web UI · `engine.py` detection/matching/clustering · `db.py` SQLite · `queries.py` · `jobs.py` background jobs ·
`people/` reference photos · `data/` index, thumbnails (delete to reset).
Your photos are only read, never modified. Server listens on 127.0.0.1 only.

## Inspiration
- Inspired by MariyaSha's real-time face recognition project (https://github.com/MariyaSha/FaceRecognition) that combines YOLO detection with OpenCV's LBPH recognizer

## Authors
Mohammad Kadkhodaei + Claude
