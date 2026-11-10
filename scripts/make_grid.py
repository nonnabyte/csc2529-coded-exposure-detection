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
# follow-ups at J in {10, 30, 100}, where the blur / noise trade-off bites (README, "why windows"):
# a speed-aware code (one learned code per speed bin; the decoder sees the code),
# M=16 (more possible codes) from random and flutter inits with matching M=16 windows,
# and a fixed flutter code with a detection-trained decoder
FOLLOW_J = [10, 30, 100]
M16 = {"sim": {"M": 16}}
FOLLOW = {
    "cond_det": {"code": {"type": "conditional", "light_bins": 1, "speed_bins": 4, "append_code": True}},
    "flutter_det": {"code": {"type": "flutter", "flutter_open": 0.5}},
    "m16_temporal_det": {"code": {"type": "temporal"}, **M16},
    "m16_flinit_det": {"code": {"type": "temporal", "init": "flutter"}, **M16},
    **{f"m16_single_{k}_det": {"code": {"type": "single", "length": k}, **M16} for k in (2, 3, 4, 6, 8)},
}
# option 2: no decoder, the detector itself is fine-tuned on the tone-mapped capture
FINETUNE = {f"single_{k}_ft": {"code": {"type": "single", "length": k}, "decoder": {"type": "none"},
                               "detector": {"trainable": True}, "loss": {"recon": 0.0}}
            for k in (1, 2, 3, 4, 8)}
# option 1 (configs/A_obj): objects move independently over a slowly panning background
OBJ_J = [10, 30, 100]
OBJ = {**DET_SINGLES,
       "temporal_det": {"code": {"type": "temporal"}},
       "pixel_det": {"code": {"type": "pixel", "append_code": True}},
       "burst_det": {"code": {"type": "burst", "n": 8}}}


def write(out_dir, name, over):
    cfg = {"base": "base.yaml", "name": name, **over}
    (out_dir / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


def main():
    out = Path(__file__).resolve().parents[1] / "configs" / "A"
    for J in LIGHTS:
        for cap, over in {**CAPTURES, **DET_SINGLES}.items():
            write(out, f"J{J}_{cap}", {**over, "sim": {"J": J}})
    for J in FOLLOW_J:
        for cap, over in FOLLOW.items():
            write(out, f"J{J}_{cap}", {**over, "sim": {**over.get("sim", {}), "J": J}})
    for J in LIGHTS:
        for cap, over in FINETUNE.items():
            write(out, f"J{J}_{cap}", {**over, "sim": {"J": J}})
    obj = out.parent / "A_obj"
    obj.mkdir(exist_ok=True)
    (obj / "base.yaml").write_text(
        "# Option 1: independent object motion (data.object_subframes); otherwise Setting A.\n"
        "base: ../A/base.yaml\n"
        "sim:\n"
        "  motion: objects\n"
        "  speed: [0.0, 20.0]          # per-object speed, px / frame\n"
        "  bg_speed: [0.0, 4.0]        # slow camera pan\n"
        "  max_objects: 8              # largest labelled boxes that move\n")
    for J in OBJ_J:
        for cap, over in OBJ.items():
            write(obj, f"J{J}_{cap}", {**over, "sim": {**over.get("sim", {}), "J": J}})
    # v2 (PLAN_V2, Stage 4): Argoverse-HD + realistic simulator; same captures + controls
    v2 = out.parent / "V2"
    for J in LIGHTS:
        for cap, over in {**CAPTURES, **DET_SINGLES}.items():
            write(v2, f"J{J}_{cap}", {**over, "sim": {"J": J}})
    # read-noise sweep (Cossairt: coding can only win when read noise dominates)
    sweep = {**DET_SINGLES, "temporal_det": CAPTURES["temporal_det"], "pixel_det": CAPTURES["pixel_det"],
             "burst": CAPTURES["burst"]}
    for tag, scale in (("rs04", 0.4), ("rs25", 2.5)):
        d = out.parent / f"V2_{tag}"
        d.mkdir(exist_ok=True)
        (d / "base.yaml").write_text(f"# read-noise sweep: ELD read + row noise x {scale}\n"
                                     f"base: ../V2/base.yaml\nsim:\n  read_scale: {scale}\n")
        for J in (10, 100):
            for cap, over in sweep.items():
                write(d, f"J{J}_{cap}", {**over, "sim": {"J": J}})
    lc2 = {"train": {"steps": 40000, "keep_ckpts": [10000, 20000, 30000, 40000]}, "sim": {"J": 30}}
    write(v2, "lc_J30_single_8", {**CAPTURES["single_8"], **lc2})
    write(v2, "lc_J30_temporal_det", {**CAPTURES["temporal_det"], **lc2})
    # learning-curve check (plan decision 3): J=30, long and temporal_det, 40k steps
    lc = {"train": {"steps": 40000, "keep_ckpts": [10000, 20000, 30000, 40000]}, "sim": {"J": 30}}
    write(out, "lc_J30_single_8", {**CAPTURES["single_8"], **lc})
    write(out, "lc_J30_temporal_det", {**CAPTURES["temporal_det"], **lc})


if __name__ == "__main__":
    main()
