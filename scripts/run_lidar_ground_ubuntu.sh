#!/usr/bin/env bash
# Run from the expanded sensor-fusion-fault-localization checkout.
set -euo pipefail
BASE="${BASE:-/mnt/3D10B36523559581/Gianluca}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="${PY:-$BASE/stage2-clean/env/bin/python}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
VOD="${VOD:-$BASE/../View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC}"
DATA="${DATA:-$BASE/Cache}"
variant=lidar_ground_completion_v3
preprocess=()
if [[ "${VOXEL_AVERAGE:-0}" == 1 ]]; then
  variant="${variant}_centroids"
  preprocess=(--voxel-average)
fi
OUT="${OUT:-$BASE/sensor_fusion_outputs/$variant}"
CACHE="${CACHE:-$BASE/Cache/$variant}"
GEOMETRY="${GEOMETRY:-$BASE/lidar_geometry.json}"
mode="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
  cache)
    "$PY" -u -m scripts.cache_lidar_ground_completion --geometry "$GEOMETRY" \
      --data-root "$DATA" --vod-root "$VOD" --output "$CACHE" --workers "${WORKERS:-4}" "${preprocess[@]}" "$@" ;;
  prior)
    "$PY" -u -m scripts.evaluate_lidar_ground_prior --cache "$CACHE" --output "$OUT/prior" "$@" ;;
  direct_unet|residual_unet|residual_unet_distance_weighted|diffusion_x0|diffusion_x0_steps4|diffusion_x0_steps4_no_intensity_scanline|diffusion_x0_steps4_linear_distance|diffusion_epsilon)
    "$PY" -u -m scripts.train_lidar_ground_completion --config "configs/lidar_ground_$mode.json" \
      --cache "$CACHE" --output "$OUT/$mode" --workers "${WORKERS:-4}" --batch-size "${BATCH_SIZE:-2}" "$@" ;;
  eval)
    model="${1:?Specify the trained model directory name}"; shift
    case "$model" in
      diffusion_x0_steps4*) steps=(4) ;;
      diffusion_*) steps=(4 8 16 32) ;;
      *) steps=(8) ;;
    esac
    "$PY" -u -m scripts.evaluate_lidar_ground_completion --cache "$CACHE" \
      --checkpoint "$OUT/$model/best_ground_iou.ckpt" --output "$OUT/$model" --steps "${steps[@]}" "$@" ;;
  view)
    pairs=()
    if [[ -f "$OUT/prior/steps_8/calibration.json" ]]; then
      pairs+=(--pair prior "$OUT/prior/steps_8/calibration.json")
    fi
    for model in direct_unet diffusion_epsilon diffusion_x0 diffusion_x0_steps4 diffusion_x0_steps4_no_intensity_scanline diffusion_x0_steps4_linear_distance residual_unet residual_unet_distance_weighted; do
      step=8
      if [[ "$model" == diffusion_x0_steps4* ]]; then step=4; fi
      calibration="$OUT/$model/steps_$step/calibration.json"
      if [[ -f "$calibration" ]]; then
        pairs+=(--pair "$OUT/$model/best_ground_iou.ckpt" "$calibration")
      fi
    done
    if [[ ${#pairs[@]} -eq 0 ]]; then
      echo "Run the prior or model evaluation before opening a comparison" >&2
      exit 2
    fi
    "$PY" -u -m scripts.visualize_lidar_ground_completion --cache "$CACHE" --output "$OUT/views" \
      --device cuda "${pairs[@]}" "$@"
    echo "Open the HTML or PNG files in $OUT/views" ;;
  *) echo "Choose cache, prior, direct_unet, residual_unet, residual_unet_distance_weighted, diffusion_x0, diffusion_x0_steps4, diffusion_x0_steps4_no_intensity_scanline, diffusion_x0_steps4_linear_distance, diffusion_epsilon, eval MODEL or view" ;;
esac
