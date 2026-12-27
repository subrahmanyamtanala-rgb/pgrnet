# Running PGR-Net on a Cloud / Linux GPU

This machine has no usable CUDA GPU for full training, so run `scripts/run_all.sh` on a Linux GPU box (e.g., Google Colab T4/L4/A100, Kaggle T4/P100, university cluster, or cloud VM).

## 1. Environment setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pytest -q tests
```

> Adjust `cu124` to match your GPU driver's CUDA version (check with `nvidia-smi`).

## 2. Dataset layout

Download the public datasets from their official pages and place them as:

```text
data/UIEB/raw-890
data/UIEB/reference-890
data/UIEB/challenging-60
data/LSUI/input
data/LSUI/GT
data/EUVP/test_samples/Inp
data/EUVP/test_samples/GTr
data/U45/raw
```

Optional: if you have the official LSUI test list, export `LSUI_TEST_LIST=/path/to/list.txt` before running `run_all.sh`.

Optional deep baseline outputs:
- For **Table 3** (UIEB T90): place each method's 90 enhanced images in `results/deep/<MethodName>/`.
- For **Table 4** (cross-dataset): place outputs in `results/deep_c60/<MethodName>/`, `results/deep_u45/<MethodName>/`, `results/deep_euvp/<MethodName>/`, and `results/deep_lsui/<MethodName>/`.

## 3. Run the full suite

```bash
bash scripts/run_all.sh
```

Environment variables you can override:
- `SEEDS="0 1 2"` (default)
- `EPOCHS=200` (default for UIEB)
- `SYN_EPOCHS=100` (default for synthetic recovery)
- `SKIP_EXISTING=1` (resume safely without retraining checkpoints whose `best.pt` already exists)
- `LSUI_TEST_LIST=/path/to/lsui_test.txt` (optional)

Quick smoke check first (~1 minute on GPU):

```bash
SEEDS="0" EPOCHS=2 SYN_EPOCHS=2 bash scripts/run_all.sh
```

Or open `scripts/PGRNet_GPU_Runner.ipynb` directly on Google Colab or Kaggle.

## 4. What to send back for filling the manuscript

Zip and send:
- `tables/` (all CSV, TeX, and JSON files)
- `splits/` (exact train/val/test lists for reproducibility & Zenodo release)
- One `runs/uieb_full_s0/config.json` (records PyTorch version and GPU device name)
- Output of `nvidia-smi --query-gpu=name,driver_version --format=csv,noheader`
- Optional: 2–3 representative image stems from `results/uieb_full_s0/{J,J_phys,gate,z}/` for Discussion figures
