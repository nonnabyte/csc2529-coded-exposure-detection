"""Write the Setting-A run configs (EXPERIMENT_PLAN, Sec. 6).

    python scripts/make_grid.py            # main grid: 10 captures x 6 light levels
"""
from pathlib import Path

import yaml

LIGHTS = [3, 10, 30, 100, 300, 3000]
CAPTURES = {     # name: overrides; fixed captures train the decoder with the reconstruction loss
    "single_1": {"code": {"type": "single", "length": 1}, "loss": {"det": 0.0}},
    "single_2": {"code": {"type": "single", "length": 2}, "loss": {"det": 0.0}},
    "single_4": {"code": {"type": "single", "length": 4}, "loss": {"det": 0.0}},
    "single_8": {"code": {"type": "single", "length": 8}, "loss": {"det": 0.0}},
    "burst": {"code": {"type": "burst", "n": 8}, "loss": {"det": 0.0}},
    "flutter": {"code": {"type": "flutter", "flutter_open": 0.5}, "loss": {"det": 0.0}},
    "temporal_det": {"code": {"type": "temporal"}},
    "temporal_rec": {"code": {"type": "temporal"}, "loss": {"det": 0.0}},
    "pixel_det": {"code": {"type": "pixel", "append_code": True}},
    "pixel_rec": {"code": {"type": "pixel", "append_code": True}, "loss": {"det": 0.0}},
}
# control: fixed single exposures with a detection-trained decoder, to separate the
# learned code from the task loss (the learned codes are mostly one open window;
# k=3 is the window learned at J=10 and 30)
DET_SINGLES = {f"single_{k}_det": {"code": {"type": "single", "length": k}} for k in (1, 2, 3, 4, 8)}


def write(out_dir, name, over):
    cfg = {"base": "base.yaml", "name": name, **over}
    (out_dir / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


def main():
    out = Path(__file__).resolve().parents[1] / "configs" / "A"
    for J in LIGHTS:
        for cap, over in {**CAPTURES, **DET_SINGLES}.items():
            write(out, f"J{J}_{cap}", {**over, "sim": {"J": J}})
    # learning-curve check (plan decision 3): J=30, long and temporal_det, 40k steps
    lc = {"train": {"steps": 40000, "keep_ckpts": [10000, 20000, 30000, 40000]}, "sim": {"J": 30}}
    write(out, "lc_J30_single_8", {**CAPTURES["single_8"], **lc})
    write(out, "lc_J30_temporal_det", {**CAPTURES["temporal_det"], **lc})


if __name__ == "__main__":
    main()
