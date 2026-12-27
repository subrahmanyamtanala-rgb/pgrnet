# PGR-Net: physics-gated residual learning for underwater image enhancement

Code for the paper *"Physics-gated residual learning for underwater image enhancement with testable model-validity maps"* (S. Tanala, submitted to an Elsevier journal). Repository: https://github.com/subrahmanyamtanala-rgb/pgrnet.

<!-- After the first GitHub release is archived by Zenodo, add the DOI badge here:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX) -->

PGR-Net splits enhancement into two parts:

* **Physics branch.** One shared relative range map `z(x)` and nine per-image scalars (`βD_c`, `βB_c`, `B∞_c`) parameterise the revised underwater image formation model (Akkaynak & Treibitz, CVPR 2018). Inverting it gives `J_phys`.
* **Gated residual.** A learned correction `R(x)` is added only where a gate `g(x) ∈ [0, 1]` opens: `J = J_phys + g ⊙ R`. A penalty keeps the gate low, so `g` is a map of where the physics model fails. Two scripts test this claim against data.

## Status of results

Benchmark results from three seeds on two Tesla T4 GPUs are in `tables/` (per-image CSVs and JSONs). Every number in the manuscript is computed from these files by `stats_tables.py` or read directly from the JSONs. The `nogate` validation-gate values quoted in the ablation text come from `runs/uieb_nogate_s*/log.jsonl` and `runs/uieb_full_s*/log.jsonl`; those logs and each run's `config.json` are included under `runs/`.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision          # choose the build for your CUDA from pytorch.org
pip install -r requirements.txt
pytest -q tests                        # 5 tests, CPU, a few seconds
```

Versions used for the smoke tests: Python 3.13, torch 2.16, numpy 2.5, opencv 5.0, scikit-image 0.26, scipy 1.18, scikit-learn 1.9, pandas 3.0.

## Data

Download from the official pages and arrange as:

```
data/UIEB/raw-890  data/UIEB/reference-890  data/UIEB/challenging-60
data/LSUI/input    data/LSUI/GT
data/EUVP/test_samples/Inp  data/EUVP/test_samples/GTr
data/U45/raw
```

Datasets are not redistributed here. Check each dataset's licence.

## Reproduce everything

```bash
bash scripts/run_all.sh              # SEEDS="0 1 2" EPOCHS=200 by default
```

| Paper item | Script(s) | Output |
|---|---|---|
| Table 3, UIEB T90 comparison | `train.py`, `test.py`, `baselines_classical.py`, `eval_folder.py`, `stats_tables.py` | `tables/uieb_t90.csv`, `.tex` |
| Table 4, cross-dataset | `test.py`, `eval_folder.py` | `tables/{lsui,euvp}_cross.csv`, `tables/{c60,u45}.csv` |
| Table 5, ablations | `train.py --mode ...`, `--w-phys 0`, `--w-gate 0` | `tables/uieb_t90_ablation.tex` |
| Table 6, gate tests | `gate_diagnostic.py` (real), `synth.py` + `synth_recovery.py` (synthetic, scene-disjoint) | `tables/gate_uieb_*_s*.json`, `tables/syn_recovery_*.json` |
| Table 6, null predictors and threshold sweep | `gate_diagnostic.py` (keys `null`, `auroc_median_by_tau`), `synth_recovery.py` (keys `null_*_spot_auroc`), `null_spot_baseline.py` (no model, CPU) | `tables/gate_uieb_{full,free_maps,nogate}_s*.json`, `tables/syn_null_spot.json` |
| Native-resolution T90 | `test.py --size 0`, `eval_folder.py --size 0` | `tables/uieb_t90_native.csv` |
| Table 7, efficiency | `profile_model.py` | `tables/profile.json` |
| Fig. 1, Fig. 2 | `figures/make_figures.py` | `figures/*.pdf` |

### Protocol choices that differ from many UIE papers

* **No test-set model selection.** `make_splits.py` holds 100 of the 800 UIEB training pairs out for validation. T90 is scored once.
* **One metric implementation.** `pgrnet/metrics.py` scores every method, baselines included. UIQM and UCIQE differ between public implementations, so do not mix these values with numbers copied from other papers.
* **Three seeds, paired tests.** `stats_tables.py` reports mean ± s.d. over seeds and Holm-corrected Wilcoxon tests on per-image PSNR.
* **Deep baselines.** Put each method's outputs for the same 90 images in `results/deep/<Name>/`; `run_all.sh` scores them. State in the paper whether they come from released weights (which may have seen T90) or from retraining on `splits/uieb_train.txt`.

## Single commands

```bash
python train.py --raw data/UIEB/raw-890 --ref data/UIEB/reference-890 \
  --train-split splits/uieb_train.txt --val-split splits/uieb_val.txt --mode full --seed 0 --out runs/uieb_full_s0
python test.py --ckpt runs/uieb_full_s0/best.pt --raw path/to/images --out results/mine --save-maps --size 0
```

`test.py` writes the enhanced image `J/`, plus `J_phys/`, `gate/`, `z/` and `coefficients.json` (the nine coefficients and mean gate of each image).

## Layout

```
pgrnet/model.py      PGR-Net and its ablation modes
pgrnet/losses.py     L1, SSIM, re-degradation, gate and range-smoothness terms
pgrnet/metrics.py    PSNR, SSIM, UIQM, UCIQE
pgrnet/data.py       paired / unpaired loaders
train.py test.py eval_folder.py make_splits.py stats_tables.py
gate_diagnostic.py synth.py synth_recovery.py baselines_classical.py profile_model.py
scripts/run_all.sh   the full experiment plan
figures/             figure script and the two method figures
tests/               unit tests
```

## Citation

See `CITATION.cff`. Licence: MIT.
