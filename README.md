# TRAJ_Social_SocialLSTM

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 1).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI-MOTS GT tracks (image-plane centroids) |
| Verdict | **pass** - converged, below static ADE |
| Metric | ADE x100 = **2.6081** (reference: chance / trivial baseline = 3.1891) |
| Training loss, first 10 % → last 10 % | -2.19976 → -5.29072 |
| Compute | 0.027 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

FDE 5.192; constant velocity ADE/FDE 3.552/6.631; test windows 3232; steps 8000

## Method and Workshop deviations

See the docstring at the top of `code/traj.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/traj.py --model sociallstm
python - <<'EOF'
import json; print(json.load(open("runs/traj_sociallstm/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
