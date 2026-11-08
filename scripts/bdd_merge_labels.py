"""Merge the per-image BDD100K labels (bdd100k_labels.zip: 100k/<split>/<name>.json)
into one det_20-style list per split, which src/data.py reads:

    python scripts/bdd_merge_labels.py $DATA/bdd100k/bdd100k_labels.zip $DATA/bdd100k

writes <root>/labels/merged/det_{train,val}.json with records
{name: <name>.jpg, attributes: {timeofday, ...}, labels: [{category, box2d}, ...]}.
"""
import json
import sys
import zipfile
from pathlib import Path


def main():
    src, root = sys.argv[1], Path(sys.argv[2])
    out = root / "labels" / "merged"
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as z:
        for split in ("train", "val"):
            recs = []
            for n in sorted(z.namelist()):
                if not (n.startswith(f"100k/{split}/") and n.endswith(".json")):
                    continue
                d = json.loads(z.read(n))
                objs = [o for f in d.get("frames", [])[:1] for o in f.get("objects", []) if "box2d" in o]
                recs.append({"name": d["name"] + ".jpg", "attributes": d.get("attributes", {}),
                             "labels": [{"category": o["category"], "box2d": o["box2d"]} for o in objs]})
            (out / f"det_{split}.json").write_text(json.dumps(recs))
            print(split, len(recs))


if __name__ == "__main__":
    main()
