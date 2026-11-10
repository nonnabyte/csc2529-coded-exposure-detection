"""Prepare Argoverse-HD (Li et al., ECCV 2020) for the v2 pipeline (PLAN_V2, Stage 1).

    python scripts/argo_prepare.py "<Kaggle archive.zip>" <out_dir> [--workers 8]

Reads the Kaggle zip (Argoverse-1.1 ring_front_center frames + Argoverse-HD
annotations) without unpacking it and writes
  <out>/frames/<official split>/<seq uid>/<fid:04d>.jpg   960x600 (0.5 scale), JPEG q95
  <out>/annotations/<split>.json                 per sequence: frames with
      timestamp (ns) and boxes [x1, y1, x2, y2] at 960x600, COCO label id,
      track id, iscrowd / ignore flags
  <out>/split.json                               our split (below)

Split (by video, never by frame): official val (24 videos) -> test; official
train (65 videos) ranked by crc32 of the video id, every 10th -> val, rest ->
train. Videos whose mean brightness is below DARK_LEVEL are taken out of all three
and kept as "dark", a small real low-light test. Test-split frames are skipped:
their annotations are held out by the challenge.
"""
import argparse
import io
import json
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

SIZE = (960, 600)                 # W, H: half of 1920x1200 (the authors' 0.5 scale)
SCALE = 0.5
QUALITY = 95
DARK_LEVEL = 70.0                 # mean grey level (0-255) of a video's middle frame
# Argoverse-HD category id -> torchvision COCO label id
ARGO_TO_COCO = {0: 1, 1: 2, 2: 3, 3: 4, 4: 6, 5: 8, 6: 10, 7: 13}   # person ... stop sign
FRAMES = "Argoverse-1.1/tracking/{split}/{uid}/ring_front_center/{name}"
ANN = "Argoverse-HD/annotations/{split}.json"


_ZIP = None


def _open_zip(path):
    """Worker initializer: parse the zip's directory (67k entries) once per process."""
    global _ZIP
    _ZIP = zipfile.ZipFile(path)


def resize_job(args):
    member, dst = args
    if dst.exists():
        return
    img = Image.open(io.BytesIO(_ZIP.read(member))).convert("RGB")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    img.resize(SIZE, Image.LANCZOS).save(tmp, format="JPEG", quality=QUALITY)
    tmp.replace(dst)                   # atomic: an interrupted run never leaves half a file


def brightness(z, member):
    img = Image.open(io.BytesIO(z.read(member))).convert("L").resize((96, 60))
    return sum(img.tobytes()) / (96 * 60)


def sequences(d):
    """Annotation JSON -> {uid: {"frames": [...]}} with boxes per frame."""
    boxes = {}
    for a in d["annotations"]:
        x, y, w, h = a["bbox"]
        boxes.setdefault(a["image_id"], []).append(
            {"box": [round(v * SCALE, 2) for v in (x, y, x + w, y + h)],
             "label": ARGO_TO_COCO[a["category_id"]], "track": a["track"],
             "iscrowd": bool(a["iscrowd"]), "ignore": bool(a.get("ignore", False))})
    out = {}
    for im in sorted(d["images"], key=lambda i: (i["sid"], i["fid"])):
        uid = d["seq_dirs"][im["sid"]].split("/")[1]
        out.setdefault(uid, {"frames": []})["frames"].append(
            {"fid": im["fid"], "name": im["name"], "t_ns": int(im["name"].split("_")[-1][:-4]),
             "boxes": boxes.get(im["id"], [])})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(args.zip)

    seqs, dark = {}, {}
    for official in ("train", "val"):
        seqs[official] = sequences(json.loads(z.read(ANN.format(split=official))))
        for uid, s in seqs[official].items():
            mid = s["frames"][len(s["frames"]) // 2]["name"]
            level = brightness(z, FRAMES.format(split=official, uid=uid, name=mid))
            s["brightness"] = round(level, 1)
            if level < DARK_LEVEL:
                dark[uid] = official
        (out / "annotations" / f"{official}.json").write_text(json.dumps(seqs[official]))

    train = sorted((u for u in seqs["train"] if u not in dark), key=lambda u: zlib.crc32(u.encode()))
    split = {"train": sorted(train[i] for i in range(len(train)) if i % 10),
             "val": sorted(train[i] for i in range(0, len(train), 10)),
             "test": sorted(u for u in seqs["val"] if u not in dark),
             "dark": sorted(dark),
             "official": {u: o for o in seqs for u in seqs[o]}}
    (out / "split.json").write_text(json.dumps(split, indent=1))
    print({k: len(v) for k, v in split.items() if k != "official"}, "dark:", dark)

    jobs = [(FRAMES.format(split=o, uid=u, name=f["name"]),
             out / "frames" / o / u / f"{f['fid']:04d}.jpg")
            for o in seqs for u, s in seqs[o].items() for f in s["frames"]]
    with ProcessPoolExecutor(args.workers, initializer=_open_zip, initargs=(args.zip,)) as ex:
        for i, _ in enumerate(ex.map(resize_job, jobs, chunksize=64)):
            if i % 5000 == 0:
                print(f"{i}/{len(jobs)} frames", flush=True)
    print(f"done: {len(jobs)} frames -> {out}")


if __name__ == "__main__":
    main()
