# LiDAR-only ground completion

This independent branch learns where a missing first return is ground and how far along its laser ray it lies. It has no dependency on radar measurements, a radar cache, a trained object model, or a latent autoencoder. The optional fusion command consumes the two branches' proposals after independent inference. All commands start at the root of `sensor-fusion-fault-localization` (tested against `417aaa9`). They do not use the older radar training checkout as a Python package.

## Optional voxel averaging

The default path keeps measured points unchanged. Enable centroid preprocessing for a separate experiment. Run in the repository root with the geometry JSON described below. The switch chooses separate cache and run directories when CACHE and OUT are unset. Existing explicit path overrides take precedence.

```bash
export VOXEL_AVERAGE=1
unset CACHE OUT
L=scripts/run_lidar_ground_ubuntu.sh
bash "$L" cache --split train val
bash "$L" prior
bash "$L" view --indices 0 2
```

For 20 × 20 × 25 cm voxels, use `bash "$L" cache --split train val --voxel-size 0.2 0.2 0.25` in a fresh cache. The default is 20 cm per axis. The Python cache CLI also accepts `--voxel-average` directly. Train and evaluate with the same environment. Cache settings propagate to the training dataset, validation, viewer, checkpoint, and standalone export. Merge reads the voxel size from the ground NPZ, or accepts the same flags for raw proposals. Existing checkpoints from a different grid are incompatible with the new cache. To return to the original experiment, unset VOXEL_AVERAGE and restore the original CACHE and OUT paths.

In each frame, `voxel.py` groups XYZ by floor(XYZ / voxel_size) relative to the LiDAR origin, including negative coordinates. Each output position is the arithmetic mean of the positions in that cell. Column four is averaged as intensity when present. XYZ-only input stays XYZ. Additional attributes use the first contributor. Unavailable intensity is zero-padded when combining different input widths. Use measured XYZI sources for intensity-based detection. The compressed Stage II faults have no intensity to recover.

Clean LiDAR and faulty LiDAR are reduced independently **before** projection, segmentation and supervision. Conditional features never read the clean centroid cloud. Generated proposals are reduced independently per branch, with averaged confidence. After angular arbitration the merged scan is reduced again, weighting centroids by contributor counts. Provide raw faulty points to the merger and preserve ground_population or object_population for pre-averaged proposals. The output population counts all contributors. Provenance 3 means mixed sources. Bits 1, 2, 4 of source_flags identify measured, ground and object contributions. In this mode preservation measures retained original voxels. Centroids can shift to different angular cells, and distinct voxels can still project to one ray. Exact IoU stays on the 20 cm cubic evaluation grid. Geometric point counts and nearest-neighbour metrics use centroids. Accepted rays, hallucination counts, range and coverage diagnostics remain ray-based.

### Detector-only comparison with existing reconstructions

To avoid retraining, process the five existing **complete scans** with one grid, once per frame. This separate conversion is also suitable for unmodified radar outputs. Each input can be a file or directory of XYZI float32 BIN, XYZ/XYZI NPY or NPZ containing `points`. Supply raw clouds from the same frames, in the same LiDAR coordinate frame. The tool writes detector points in matching subdirectories and leaves source files alone. It never uses the clean samples to change another variant.

```bash
python -m scripts.voxel_average_lidar \
  --clean "$CLEAN" --faulty "$FAULTY" --ground "$GROUND_RECONSTRUCTED" \
  --object "$OBJECT_RECONSTRUCTED" --combined "$COMBINED_RECONSTRUCTED" \
  --voxel-size 0.2 0.2 0.2 --output "$BASE/detector_centroids"
```

The example results below use the original point representation. In a separate four-frame, single-epoch residual smoke check with averaging, validation frame 00000 had 25,725 clean, 16,282 faulty and 20,989 ground-reconstructed centroids. The default-grid smoke test used estimated beam geometry. The object merger was tested with mock proposals.

## Start on Ubuntu

Extract the source overlay into this repository. Use Python 3.11, PyTorch 2.4 or newer, NumPy, SciPy, Pillow and tqdm. The launcher defaults to the existing Stage II Python and the cached partial-loss frames on the professor machine. Point PY to a compatible environment if those dependencies are absent. Do not mix the two source trees on PYTHONPATH. If TensorBoard is installed, training also writes event files. Epoch metrics are always saved to history.jsonl.

```bash
export BASE=/mnt/3D10B36523559581/Gianluca
export PY="$BASE/stage2-clean/env/bin/python"
export VOD="$BASE/../View-of-Delft/view_of_delft_detection_PUBLIC/view_of_delft_PUBLIC"
export DATA="$BASE/Cache"
export CACHE="$BASE/Cache/lidar_ground_completion_v3"
export OUT="$BASE/sensor_fusion_outputs/lidar_ground_completion_v3"
export GEOMETRY="$BASE/lidar_geometry.json"
L=scripts/run_lidar_ground_ubuntu.sh
"$PY" -m unittest discover -s tests -p test_lidar_ground_completion.py
bash "$L" cache --split train val --surface configs/lidar_ground_geometric.json
bash "$L" prior
bash "$L" view --indices 0 1 2
```

**Supply your sensor JSON at GEOMETRY.** This is an input path, not a file bundled with the overlay. Use the existing RangeGeometry schema with ascending measured `beam_elevations_rad`, `azimuth_bins`, `azimuth_span_rad`, `azimuth_offset_rad`, `min_range_m`, `max_range_m` and optional `max_beam_error_rad`. Native rows need not be evenly spaced. The uniform virtual JSON in the local range5 dataset is rejected. Each split manifest includes point counts, assigned returns, collisions and XYZ round-trip p95 in metres per frame. Assignment counts include out-of-FOV originals in the denominator. Review the audit before training.

A reproducible, explicitly unverified small example uses the existing full-scan radar experiment artifacts and estimates nonuniform peaks from up to 64 faulty training scans. This loads no radar files. Use this only to exercise the code while obtaining a verified calibration. The assumed 64 peaks and 2048 columns are experimental. A large collision fraction makes missing-ray labels unreliable.

```bash
export DATA="$PWD/outputs_local/vod_range5_full_local/samples"
export OUT="$PWD/outputs_local/ground_example"
export CACHE="$OUT/cache"
export GEOMETRY="$OUT/estimated.json"
bash "$L" cache --estimate-rows 64 --azimuth-bins 2048 --limit 4 --workers 2
bash "$L" prior
BATCH_SIZE=1 bash "$L" residual_unet --epochs 1
bash "$L" eval residual_unet
bash "$L" view --indices 0 2
```

Restore the first block's environment for real runs. Use a fresh cache and output path for each geometry, ground method, split subset, or independent fault-map policy. Run these commands separately as needed. Training is never started by caching, baseline evaluation or visualization.

```bash
bash "$L" direct_unet
bash "$L" residual_unet
bash "$L" diffusion_x0
bash "$L" diffusion_epsilon
for name in direct_unet residual_unet diffusion_x0 diffusion_epsilon; do
  bash "$L" eval "$name"
done
bash "$L" view --indices 0 2 12
"$PY" -m scripts.demo_lidar_ground_completion --output "$OUT/views"
"$PY" -m tensorboard.main --logdir "$OUT"
```

The standard diffusion evaluations compare 4, 8, 16 and 32 DDIM steps. The `diffusion_x0_steps4` preset uses four DDIM steps for validation, checkpoint selection, previews and its default evaluation. Training still samples one timestep from the 100-step schedule. This preset carries over the distance-weighted ADD penalty from the residual trial.

Use `BATCH_SIZE=1 WORKERS=4 bash "$L" diffusion_x0 --amp --augment` for a lower-memory trial with azimuth reflection. Resume by appending `--resume` to the same training command. Use a fresh OUT for a new experiment. The default launcher uses batch 2 and 4 workers. The synthetic crossing command draws a 6% grade, side street, curb, wide missing sector and foreground vehicle with separate offset object proposals. These synthetic proposals exercise fusion and do not measure radar performance.

### Test and standalone export

Cache test frames from the **same fault source** if they exist. Public VoD testing lacks label_2. Supply labels if available, or explicitly opt out of box filtering and mark those metrics as weaker supervision. Never tune on test. This example assumes the same settings and calibrated training/validation data from the first block.

```bash
bash "$L" cache --split test --without-boxes
bash "$L" prior --split test
bash "$L" eval residual_unet --split test
bash "$L" eval diffusion_x0 --split test
bash "$L" view --split test --indices 0 1
```

For inference, provide a finite floating point LiDAR-frame N×3 or N×4 (XYZI) NumPy array. Existing extra columns are retained. The export path reads only input, settings, frozen calibration and optional model weights. A supplied independent fault map must also be available at inference. For geometry alone omit --checkpoint and use the prior calibration file. For DDIM supply --steps and its matching calibration file.

```bash
"$PY" -m scripts.export_lidar_ground_completion \
  --input "$BASE/faulty.npy" --settings "$CACHE/settings.json" \
  --checkpoint "$OUT/residual_unet/best_ground_iou.ckpt" \
  --calibration "$OUT/residual_unet/steps_8/calibration.json" \
  --output "$OUT/ground.npz"
"$PY" -m scripts.merge_ground_object_reconstruction \
  --geometry "$GEOMETRY" --faulty "$BASE/faulty.npy" \
  --ground "$OUT/ground.npz" --objects "$BASE/objects.npz" --output "$OUT/fusion.npz"
```

The object NPZ must contain `objects` in the same LiDAR frame and may include `scores` in [0,1]. Supply scores for uncertain proposals. Missing scores imply trusted proposals. Original angular cells are locked. Objects below --object-min (0.55) cannot occlude a credible ground return. The nearest accepted return wins, with higher confidence breaking distance ties. The result contains `points` and `provenance` (0 original, 1 ground, 2 object). Generated rows are zero-padded for unavailable attributes. Original rows remain first, with their original values, dtype and order. The merger is forward-only unless --include-rear is supplied.

## Sources and separation

* `cache.py` accepts either `DATA/{train,val,test}/*.npz` with faulty_lidar_points and metadata_json, or `DATA/partial_loss_faults/<split>` containing the original byte-shuffled XYZ or XYZI BIN files and matching `DATA/fixed_frames/<split>/clean_lidar/<frame>.pt`. Fixed frames are read only for supervision. Original Stage II inputs were already cropped to a calibrated sensor sector. Configure the LiDAR half-angle to the common acquisition area when comparing cropped data. This branch cannot restore the uncropped observations. No new training faults are injected.
* Supplied VOD points to the directory containing lidar/ImageSets, lidar/training and lidar/testing. The builder checks split membership and disjoint frame IDs. Metadata paths are also supported for full scans. Both cache formats preserve the existing split and sample identities. Choose `--inputs-only` with a separate output directory for a target-free cache. It never loads fixed frames, clean files, or object labels. Independent probability maps, if explicitly requested with `--fault-map-root`, must be <split>/<sample>.npz containing fault_probability. Never supply maps computed from target differences.
* Cache version 3 uses settings.json, one manifest per split, separate inputs and targets folders, SHA-256 identities for source files, geometry and estimation settings, and atomic replacement. Repeating the cache command resumes valid records. Inputs store faulty points, nearest projected range/validity/intensity, ground labels on faulty points, fit statistics, prior XYZ/range/support/confidence, angular domain and optional independent probabilities. Target files alone contain clean coordinates, labels, intensities and first-return images.
* `config.py` reuses RangeGeometry, angular_indices, project_lidar and backproject. Ground-prior inference consumes faulty XYZ, known directions and optional external fault scores. A missing ray is eligible when it is inside the configured field and no surviving point projects to it. This includes naturally empty directions. An empty sector mask derived from clean data is never needed.
* `targets.py` independently segments clean LiDAR. It excludes annotated first returns using the repository object map and additional VoD categories. A ground ray needs confidence at least 0.12. A boxed return or a positive height error above twice the surface tolerance is non-ground. Other ambiguous occupied labels are ignored by classification. Clean absent rays are genuine no-return negatives within the configured observation window. Labels are geometric estimates and can confuse low objects, curbs, sparse patches or vegetation. No clean surface, coordinate or box affects the input map.

## Surface model and confidence

`ground_segmentation.py`, `ground_surface.py` and `ground_prior.py` fit z = ax + by + c to low spatial samples using six reweighted least-squares iterations with weight 1/(1+(error/tolerance)²). The sensor frame assumes Z up, X forward and a road below the origin. Near-sensor returns within 1 m and points outside the 60 m horizontal radius do not seed fits. The fitted global intercept must lie between −3.2 and −0.45 m. Slope magnitude is capped at 0.28. Vertical residuals must be within 0.13 m for ground membership. A second fit uses segmented observations.

Set method to global or local in a copy of the geometric JSON. For local estimates, tangent planes on a 3 m lattice use 5 m support and at least 12 subsampled inliers. Each node blends up to six predicted heights using quality divided by (1 + (distance/spacing)²)². Bilinear interpolation defines the continuous surface. Local quality combines inlier count, the smaller horizontal covariance eigenvalue, RMS error, disagreement and extrapolation. Confidence falls to zero 12 m away from the nearest supported point. The global fit provides the fallback when no local patch survives.

For a unit direction u and plane n = (−a,−b,1), the forward intersection is r = c/(n·u). For local surfaces, bracket downward crossings of r u_z − f(r u_x,r u_y) at 0.5 m horizontal increments and bisect 12 times. Choose the nearest valid bracketed root. Reject occupied rays, out-of-range values, near-parallel slopes, unsupported and unstable roots. Scale the support score by the directional crossing slope clipped to [0,0.12] divided by 0.12. The default minimum confidence is 0.015. Very narrow features can be missed between samples. A prior is a candidate, even if a real foreground occluder would hide that ground.

## Network and training

`data.py` produces [B,11,H,W] where H is the number of calibrated elevations, W is the JSON azimuth bin count. Ordered channels are faulty range divided by sensor maximum, validity, log1p(nonnegative intensity)/log(256), unit X,Y,Z, faulty ground flag, prior range divided by sensor maximum, support flag, prior confidence and external fault probability. Absent intensity or external scores become zero. Original intensity never changes. Training augmentation flips columns and negates ray Y only for mirror-symmetric azimuth grids. No vertical pooling or spatial tiles are used.

| Experiment | Model | Parameters with intensity | Output |
|---|---|---:|---|
| A | Geometric | 0 | Supported depth and confidence |
| B | Direct absolute U-Net | 6,345,091 | ADD, bounded range, log intensity |
| C | Residual U-Net | 6,345,091 | ADD, metric residual, log intensity |
| D | Direct x0 diffusion | 6,353,763 | ADD, normalized clean residual, log intensity |
| E | Epsilon diffusion | 6,353,763 | ADD, residual noise, log intensity |
| F | DDIM step comparison | Same D or E checkpoint | 4 / 8 / 16 / 32 steps |

`model.py` uses a 3×3 convolutional stem and 32/64/128/256 channels at H × ceil(W/2^i) for i = 0,1,2,3. There is one residual block at each scale, three horizontal stride-2 convolutions, then three 256-channel residual blocks with horizontal dilations 2,8,24. The decoder uses nearest horizontal upsampling and concatenated skips (384→128, 192→64, 96→32). Each block uses two GroupNorm(8)/SiLU/3×3 stages, dropout2d 0.1 before its second convolution and a projected skip when widths differ. Only full revolutions have circular horizontal padding. Each 1×1 output produces [B,H,W]. Direct mode blanks channels 8–10 (one-based) and uses all unoccupied in-FOV cells. Guided modes normally abstain without a supported prior. Set fallback true for a separate absolute head on unsupported cells. Set intensity false to disable its head.

`diffusion.py` uses 100 cosine steps by default. With f(t) = cos²((t/T + 0.008)π / (2·1.008)), cumulative alpha is the product of consecutive f ratios clamped to [0.001,1]. For verified positives x0 = (clean range − prior − training mean)/training standard deviation. Elsewhere draw independent nuisance samples from a training-only marginal residual reservoir. This prevents a target-dependent zero sentinel. Spatial differences in the real residual distribution can still affect denoising. The ADD and intensity heads only see a static pass. The second pass shares weights, adds a projected noisy image and a 32→128→32 sinusoidal time MLP to the stem. GroupNorm keeps no running state across passes.

Forward corruption is x_t = √ᾱ_t x0 + √(1−ᾱ_t) ε with Gaussian ε. For noise prediction invert this expression for x0. Starting with seeded Gaussian noise, deterministically update x_s = √ᾱ_s x̂0 + √(1−ᾱ_s) ε̂ at descending rounded timesteps, clipping normalized estimates to ±8. The output is prior + mean + std × x̂0. Optional self_condition adds a second input plane containing a detached estimate half the time in training and the previous estimate in sampling. Inference depends only on faulty features, checkpoint statistics, seed and sampler. Each evaluation frame uses seed + manifest index. Standalone export uses the base seed.

### Objectives and selection

The `residual_unet_distance_weighted` configuration increases the negative ADD cost by
1×, 1.5×, 2× and 3× at prior ranges below 10 m, 10–20 m, 20–40 m and 40 m or farther.
The multiplier applies to eligible non-ground and no-return rays. The reduction still
divides by the number of eligible negatives. Positive ADD and geometry terms use the
original weights. Train with `bash "$L" residual_unet_distance_weighted` and compare
the distance breakdown in `bash "$L" eval residual_unet_distance_weighted`.

`losses.py` defines P as eligible, verified clean ground with no faulty return. N contains eligible known non-ground and no-return rays. Empty masks contribute zero. Each term is averaged over applicable elements. Huber uses PyTorch delta 0.2 except height (0.1).

* ADD = 0.5 mean_P softplus(−logit) + 0.5 mean_N softplus(logit). Set positive_weight and negative_weight in the neural JSON.
* Depth = Huber(predicted range − clean first-return range) over P. Elevation = Huber(predicted range × u_z − measured clean Z) over P.
* Gradient = Huber of the horizontal first difference of range error. Both endpoints must be verified ground and at least one must be in P. Surviving faulty ground with range agreement below 0.15 m anchors boundaries. Clean steps ≥1 m, gaps, uncertain labels and objects are excluded.
* Intensity = Huber of predicted minus target log1p intensity over P when measured targets exist. Diffusion = MSE against normalized x0 or sampled epsilon on P intersected with prior support. Epsilon auxiliary geometry terms use √ᾱ_t weighting to temper high-noise inversion.
* Deterministic total = ADD + depth + 0.2 gradient + 0.5 elevation + 0.1 intensity. Diffusion total adds diffusion and uses depth coefficient 0.5. Override coefficients through the weights JSON object.

`train.py` uses AdamW (2e−4, decay 0.005), gradient norm clip 1, seed 3103, 50 epochs maximum and patience 10. Training writes last.ckpt, best_ground_iou.ckpt, best_ground_f1.ckpt, run.json, history.jsonl, TensorBoard events and winning epoch PNG/HTML previews. Every epoch validates loss and selects by actual reconstructed missing-ground 20 cm voxel IoU and F1. With the same pooled binary counts F1 = 2 IoU / (1 + IoU), so the two winners usually coincide. No surviving voxel contributes to these missing-ground scores.

`evaluate.py` and `metrics.py` evaluate a 0.025-spaced validation threshold grid and an abstain option. Steps directories contain calibration.json with the precision/recall curve, threshold, checkpoint and geometry identity, plus val.json or test.json. Test checks the frozen validation identity. Errors compare actual generated XYZ to measured missing first returns. Pooled global counts and frame means are reported for all missing ground and eligible rays, by fault, severity, missing-ground count, confidence and distance. Distance bins use clean range for target rays and predicted range otherwise. Exact scores deduplicate 0.2 m cubic voxels per frame. Tolerance precision/recall use directional nearest-neighbor distances at 0.1, 0.2 and 0.5 m. Chamfer is the mean of the two directional mean distances on nonempty pairs. Range/elevation errors require a paired ground ray. Coverage counts support irrespective of success. Ray success requires ≤0.2 m range error. Behind-surface counts use 0.05 m slack. Undefined paired errors are null, empty denominators for classification score zero.

`visualization.py` and viewer.html generate offline interactive point layers and range PNGs. Brightness indicates range up to 40 m or confidence for confidence layers. False positives and misses are voxel comparisons rendered at point locations. The view command includes available calibrated models. Pass --objects with a folder of matching object NPZ filenames for fused results. Without it, merged layers contain only original and generated ground. `merge.py` implements the independent branch arbitration.

## Verification and limits

Eleven new CPU tests cover synthetic flat, inclined and changing surfaces, grazing rays, sector loss, missing support, projection, FOV, box exclusion, input independence, compressed XYZ cache reuse and invalidation, original preservation, occlusion, fallback, finite objectives, head gradients and seeded sampling. The existing radar and range tests passed 40 of 41 cases. The radar CLI checkpoint height-filter assertion failed identically on the untouched base commit.

Local GPU smoke on an RTX 5060 Laptop used four existing training artifacts and four validation artifacts, batch 1, one epoch per neural model, estimated 64 × 2048 geometry and no full training. Two validation frames have total loss. Only 6,489 of 43,093 missing ground returns have supported priors. First validation frame p95 round trip was 0.0755 m but 30,543 of 57,044 assigned returns collided. These are execution checks, unsuitable for selecting a production model. No real sensor beam table, full Ubuntu fault cache, measured object-branch outputs, full training or held-out test results were available. Stage II compatibility was exercised on a local folder fixture and synthetic byte-shuffled input. Ground thresholds, camera boxes and local plane tolerances require review on real sequences.

| Smoke configuration | Threshold | All-missing exact IoU |
|---|---:|---:|
| Geometry | 0.250 | 1.710% |
| Absolute | 0 | 0.169% |
| Residual | 0.125 | 1.771% |
| x0 at 4 / 8 / 16 / 32 | 0.175 | 0.293 / 0.300 / 0.253 / 0.271% |
| Epsilon at 4 / 8 / 16 / 32 | 0.325 / 0.350 / 0.350 / 0.350 | 0.099 / 0.114 / 0.120 / 0.119% |

All evaluated configurations preserved original attributes with zero duplicate generated angular cells. The residual smoke model still placed 45,808 of 56,036 generated points on clean no-return cells. Inspect collision rates and the ADD precision-recall curve before interpreting the visual continuity of the scanlines.
