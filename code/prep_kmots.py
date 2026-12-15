"""prep_kmots.py - KITTI-MOTS training sequences -> two small files for the batch-2 jobs. CPU, a few minutes.

    python p1/prep_kmots.py --root <data_root>/OD_MOT/home/Physical_AI/datasets/KITTI_MOTS

data/kmots_frames.npz : per sequence, grayscale frames resized to 48 x 160 (uint8)      -> video prediction
data/kmots_traj.npz   : 20-frame windows (8 observed + 12 future) of object centroids from the GT instance masks,
                        normalised by image width / height, with up to 10 neighbours per window -> trajectory jobs
Split by sequence: train 0000-0015, test 0016-0020 (no sequence in both).
Instance PNG values: class_id * 1000 + instance_id (1 car, 2 pedestrian; 10000 = ignore).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA  # noqa: E402

OBS, PRED, K = 8, 12, 10
H, W = 48, 160


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="<data_root>/OD_MOT/home/Physical_AI/datasets/KITTI_MOTS")
    a = ap.parse_args()
    root = Path(a.root)
    img_root, ins_root = root / "training" / "image_02", root / "instances"
    seqs = sorted(p.name for p in img_root.iterdir() if p.is_dir())
    if not seqs or not ins_root.exists():
        raise SystemExit(f"STOP: no sequences under {img_root} or no {ins_root}")
    frames, windows = {}, {"train": [], "test": []}
    for s in seqs:
        files = sorted((img_root / s).glob("*.png"))
        frames[s] = np.stack([np.asarray(Image.open(f).convert("L").resize((W, H), Image.BILINEAR)) for f in files])
        tracks = {}                                         # (cls, id) -> {t: (x, y)}
        for t, f in enumerate(files):
            m = ins_root / s / f.name
            if not m.exists():
                continue
            ins = np.asarray(Image.open(m)).astype(np.int64)
            hh, ww = ins.shape
            for v in np.unique(ins):
                if v in (0, 10000) or v // 1000 not in (1, 2):
                    continue
                ys, xs = np.nonzero(ins == v)
                tracks.setdefault((int(v // 1000), int(v % 1000)), {})[t] = (xs.mean() / ww, ys.mean() / hh)
        split = "train" if int(s) <= 15 else "test"
        stride = 2 if split == "train" else 4
        T = len(files)
        for key, tr in tracks.items():
            ts = sorted(tr)
            for t0 in range(ts[0], ts[-1] - OBS - PRED + 2, stride):
                if not all(t in tr for t in range(t0, t0 + OBS + PRED)):
                    continue
                xy = np.array([tr[t] for t in range(t0, t0 + OBS + PRED)], np.float32)
                nb = np.zeros((K, OBS + PRED, 2), np.float32)
                nm = np.zeros((K, OBS + PRED), np.float32)
                k = 0
                for k2, tr2 in tracks.items():
                    if k2 == key or k >= K or (t0 + OBS - 1) not in tr2:
                        continue
                    for i, t in enumerate(range(t0, t0 + OBS + PRED)):
                        if t in tr2:
                            nb[k, i], nm[k, i] = tr2[t], 1
                    k += 1
                windows[split].append((xy, nb, nm, key[0]))
        print(f"seq {s}: {T} frames, {len(tracks)} tracks", flush=True)
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / "kmots_frames.npz", **{f"seq_{s}": frames[s] for s in seqs},
                        meta=json.dumps(dict(seqs=seqs, size=[H, W], train="0000-0015", test="0016-0020")))
    out = {}
    for sp, w in windows.items():
        out[f"xy_{sp}"] = np.stack([x[0] for x in w])
        out[f"nb_{sp}"] = np.stack([x[1] for x in w])
        out[f"nm_{sp}"] = np.stack([x[2] for x in w])
        out[f"cls_{sp}"] = np.array([x[3] for x in w], np.int64)
    np.savez_compressed(DATA / "kmots_traj.npz", **out, meta=json.dumps(dict(obs=OBS, pred=PRED, k=K)))
    print(f"frames: {sum(len(v) for v in frames.values())} | trajectory windows train {len(windows['train'])} "
          f"test {len(windows['test'])}")
    print("PREP_KMOTS: OK" if windows["train"] and windows["test"] else "PREP_KMOTS: CHECK (no windows)")


if __name__ == "__main__":
    main()
