"""Thumbnails, viewer images and face crops (cached in data/)."""
from pathlib import Path

from PIL import Image, ImageOps

import config

Image.MAX_IMAGE_PIXELS = 400_000_000
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass


def _open_rgb(path, want):
    im = Image.open(path)
    try:
        im.draft("RGB", (want, want))
    except Exception:
        pass
    return ImageOps.exif_transpose(im).convert("RGB")


def render_jpeg(path, out, max_side, quality=85):
    im = _open_rgb(path, max_side)
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    im.save(out, "JPEG", quality=quality)
    return out


def face_crop(path, box, out, size=200, margin=0.4):
    """box = normalised (x1, y1, x2, y2). Saves a square-ish crop around the face."""
    im = _open_rgb(path, 2000)
    w, h = im.size
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    bw, bh = x2 - x1, y2 - y1
    side = max(bw, bh) * (1 + 2 * margin) / 2
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    crop = im.crop((int(max(0, cx - side)), int(max(0, cy - side)),
                    int(min(w, cx + side)), int(min(h, cy + side))))
    crop.thumbnail((size, size), Image.LANCZOS)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    crop.save(out, "JPEG", quality=88)
    return out
