#!/usr/bin/env bash
# Full experiment plan for the paper. Every number in the manuscript comes from
# the files this script writes under tables/. Run from the repository root.
#
# Expected layout (download the datasets from their official pages):
#   data/UIEB/raw-890  data/UIEB/reference-890  data/UIEB/challenging-60
#   data/LSUI/input    data/LSUI/GT            (+ official test list if you use one)
#   data/EUVP/test_samples/Inp  data/EUVP/test_samples/GTr
#   data/U45/raw
set -euo pipefail
SEEDS="${SEEDS:-0 1 2}"
EPOCHS="${EPOCHS:-200}"
SYN_EPOCHS="${SYN_EPOCHS:-100}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
U=data/UIEB
mkdir -p splits tables runs results

# 0. splits (100 validation images held out of the 800 training pairs)
python make_splits.py --names-dir $U/raw-890 --test 90 --val 100 --prefix splits/uieb
# LSUI is used only as a cross-dataset test set; pass its official test list if you have one
if [ -n "${LSUI_TEST_LIST:-}" ]; then
  python make_splits.py --names-dir data/LSUI/input --test 400 --val 0 --prefix splits/lsui --test-list "$LSUI_TEST_LIST"
else
  python make_splits.py --names-dir data/LSUI/input --test 400 --val 0 --prefix splits/lsui
fi

# 1. main model and ablations on UIEB, 3 seeds each
# eval_folder.py replaces existing rows for the same method name, so re-running is safe.
for mode in full residual_only physics_only ungated free_maps; do
  for s in $SEEDS; do
    if [ "$SKIP_EXISTING" != "1" ] || [ ! -f "runs/uieb_${mode}_s$s/best.pt" ]; then
      python train.py --raw $U/raw-890 --ref $U/reference-890 \
        --train-split splits/uieb_train.txt --val-split splits/uieb_val.txt \
        --mode $mode --seed $s --epochs $EPOCHS --out runs/uieb_${mode}_s$s
    fi
    python test.py --ckpt runs/uieb_${mode}_s$s/best.pt --mode $mode --raw $U/raw-890 \
      --split splits/uieb_test.txt --out results/uieb_${mode}_s$s --save-maps
    python eval_folder.py --pred results/uieb_${mode}_s$s/J --ref $U/reference-890 \
      --split splits/uieb_test.txt --method ${mode}_s$s --csv tables/uieb_t90_ablation.csv
  done
done
# loss ablations (full model)
for s in $SEEDS; do
  if [ "$SKIP_EXISTING" != "1" ] || [ ! -f "runs/uieb_nophys_s$s/best.pt" ]; then
    python train.py --raw $U/raw-890 --ref $U/reference-890 --train-split splits/uieb_train.txt \
      --val-split splits/uieb_val.txt --mode full --w-phys 0 --seed $s --epochs $EPOCHS --out runs/uieb_nophys_s$s
  fi
  if [ "$SKIP_EXISTING" != "1" ] || [ ! -f "runs/uieb_nogate_s$s/best.pt" ]; then
    python train.py --raw $U/raw-890 --ref $U/reference-890 --train-split splits/uieb_train.txt \
      --val-split splits/uieb_val.txt --mode full --w-gate 0 --seed $s --epochs $EPOCHS --out runs/uieb_nogate_s$s
  fi
  for v in nophys nogate; do
    python test.py --ckpt runs/uieb_${v}_s$s/best.pt --mode full --raw $U/raw-890 \
      --split splits/uieb_test.txt --out results/uieb_${v}_s$s
    python eval_folder.py --pred results/uieb_${v}_s$s/J --ref $U/reference-890 \
      --split splits/uieb_test.txt --method ${v}_s$s --csv tables/uieb_t90_ablation.csv
  done
done
python stats_tables.py --csv tables/uieb_t90_ablation.csv --ours full --tex tables/uieb_t90_ablation.tex

# 2. comparison table on UIEB T90: ours + classical + deep baselines
for s in $SEEDS; do
  python eval_folder.py --pred results/uieb_full_s$s/J --ref $U/reference-890 \
    --split splits/uieb_test.txt --method PGR-Net_s$s --csv tables/uieb_t90.csv
done
python baselines_classical.py --raw $U/raw-890 --split splits/uieb_test.txt --out results/classical_uieb
for m in GrayWorld CLAHE UDCP; do
  python eval_folder.py --pred results/classical_uieb/$m --ref $U/reference-890 \
    --split splits/uieb_test.txt --method $m --csv tables/uieb_t90.csv
done
# Deep baselines: put each method's outputs for the SAME 90 images in results/deep/<Name>/
# (run their released weights; outputs retrained on our split are better still).
for d in results/deep/*/; do
  [ -d "$d" ] || continue
  python eval_folder.py --pred "$d" --ref $U/reference-890 --split splits/uieb_test.txt \
    --method "$(basename "$d")" --csv tables/uieb_t90.csv
done
python stats_tables.py --csv tables/uieb_t90.csv --ours PGR-Net --tex tables/uieb_t90.tex

# 3. no-reference sets (C60, U45) and cross-dataset generalisation (UIEB-trained model + classical baselines + optional deep baselines)
for s in $SEEDS; do
  python test.py --ckpt runs/uieb_full_s$s/best.pt --raw $U/challenging-60 --out results/c60_full_s$s
  python eval_folder.py --pred results/c60_full_s$s/J --method PGR-Net_s$s --csv tables/c60.csv
  python test.py --ckpt runs/uieb_full_s$s/best.pt --raw data/U45/raw --out results/u45_full_s$s
  python eval_folder.py --pred results/u45_full_s$s/J --method PGR-Net_s$s --csv tables/u45.csv
  python test.py --ckpt runs/uieb_full_s$s/best.pt --raw data/EUVP/test_samples/Inp --out results/euvp_full_s$s
  python eval_folder.py --pred results/euvp_full_s$s/J --ref data/EUVP/test_samples/GTr \
    --method PGR-Net_s$s --csv tables/euvp_cross.csv
  python test.py --ckpt runs/uieb_full_s$s/best.pt --raw data/LSUI/input --split splits/lsui_test.txt \
    --out results/lsui_full_s$s
  python eval_folder.py --pred results/lsui_full_s$s/J --ref data/LSUI/GT --split splits/lsui_test.txt \
    --method PGR-Net_s$s --csv tables/lsui_cross.csv
done
python baselines_classical.py --raw $U/challenging-60 --out results/classical_c60
python baselines_classical.py --raw data/U45/raw --out results/classical_u45
python baselines_classical.py --raw data/EUVP/test_samples/Inp --out results/classical_euvp
python baselines_classical.py --raw data/LSUI/input --split splits/lsui_test.txt --out results/classical_lsui
for m in GrayWorld CLAHE UDCP; do
  python eval_folder.py --pred results/classical_c60/$m --method $m --csv tables/c60.csv
  python eval_folder.py --pred results/classical_u45/$m --method $m --csv tables/u45.csv
  python eval_folder.py --pred results/classical_euvp/$m --ref data/EUVP/test_samples/GTr --method $m --csv tables/euvp_cross.csv
  python eval_folder.py --pred results/classical_lsui/$m --ref data/LSUI/GT --split splits/lsui_test.txt --method $m --csv tables/lsui_cross.csv
done
# Optional cross-dataset deep baseline outputs: place in results/deep_{c60,u45,euvp,lsui}/<Name>/
for ds in c60 u45; do
  for d in results/deep_${ds}/*/; do
    [ -d "$d" ] || continue
    python eval_folder.py --pred "$d" --method "$(basename "$d")" --csv tables/${ds}.csv
  done
done
for d in results/deep_euvp/*/; do
  [ -d "$d" ] || continue
  python eval_folder.py --pred "$d" --ref data/EUVP/test_samples/GTr --method "$(basename "$d")" --csv tables/euvp_cross.csv
done
for d in results/deep_lsui/*/; do
  [ -d "$d" ] || continue
  python eval_folder.py --pred "$d" --ref data/LSUI/GT --split splits/lsui_test.txt --method "$(basename "$d")" --csv tables/lsui_cross.csv
done
python stats_tables.py --csv tables/c60.csv --ours PGR-Net --tex tables/c60.tex
python stats_tables.py --csv tables/u45.csv --ours PGR-Net --tex tables/u45.tex
python stats_tables.py --csv tables/euvp_cross.csv --ours PGR-Net --tex tables/euvp_cross.tex
python stats_tables.py --csv tables/lsui_cross.csv --ours PGR-Net --tex tables/lsui_cross.tex

# 4. gate as a validity map: real data (vs physics error) ...
for mode in full free_maps; do
  for s in $SEEDS; do
    python gate_diagnostic.py --ckpt runs/uieb_${mode}_s$s/best.pt --mode $mode --raw $U/raw-890 --ref $U/reference-890 \
      --split splits/uieb_test.txt --json tables/gate_uieb_${mode}_s$s.json
  done
done
# same physics, no gate penalty (checkpoints from the nogate ablation, model mode "full")
for s in $SEEDS; do
  python gate_diagnostic.py --ckpt runs/uieb_nogate_s$s/best.pt --mode full --raw $U/raw-890 --ref $U/reference-890 \
    --split splits/uieb_test.txt --json tables/gate_uieb_nogate_s$s.json
done

# native-resolution scoring of T90 (no 256x256 resize)
for s in $SEEDS; do
  python test.py --ckpt runs/uieb_full_s$s/best.pt --raw $U/raw-890 --split splits/uieb_test.txt \
    --size 0 --out results/uieb_full_native_s$s
  python eval_folder.py --pred results/uieb_full_native_s$s/J --ref $U/reference-890 --split splits/uieb_test.txt \
    --size 0 --method PGR-Net_s$s --csv tables/uieb_t90_native.csv
done
# ... and synthetic data with known parameters and known out-of-model light spots
# Scene-disjoint splits: clean UIEB scenes are split FIRST so no scene appears in both syn_train and syn_test.
if [ "$SKIP_EXISTING" != "1" ] || [ ! -f "splits/syn_test.txt" ]; then
  rm -rf data/SYN
  python synth.py --clean $U/reference-890 --split splits/uieb_train.txt --out data/SYN --n 2400 --start-idx 0    --p-spot 0.3 --seed 0 --split-out splits/syn_train.txt
  python synth.py --clean $U/reference-890 --split splits/uieb_val.txt   --out data/SYN --n 300  --start-idx 2400 --p-spot 0.3 --seed 1 --split-out splits/syn_val.txt
  python synth.py --clean $U/reference-890 --split splits/uieb_test.txt  --out data/SYN --n 300  --start-idx 2700 --p-spot 0.3 --seed 2 --split-out splits/syn_test.txt
fi
for mode in full free_maps; do
  for s in $SEEDS; do
    if [ "$SKIP_EXISTING" != "1" ] || [ ! -f "runs/syn_${mode}_s$s/best.pt" ]; then
      python train.py --raw data/SYN/raw --ref data/SYN/clean --train-split splits/syn_train.txt \
        --val-split splits/syn_val.txt --mode $mode --seed $s --epochs $SYN_EPOCHS --out runs/syn_${mode}_s$s
    fi
    python synth_recovery.py --ckpt runs/syn_${mode}_s$s/best.pt --mode $mode --data data/SYN \
      --split splits/syn_test.txt --json tables/syn_recovery_${mode}_s$s.json
  done
done
# model-free predictors against the same light masks (no GPU needed)
python null_spot_baseline.py --data data/SYN --split splits/syn_test.txt --json tables/syn_null_spot.json

# 5. efficiency
python profile_model.py --sizes 256 512 1024 --json tables/profile.json
echo "done: see tables/"
