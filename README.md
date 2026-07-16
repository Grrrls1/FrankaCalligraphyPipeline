# SDT-to-CalliRewrite Robot Calligraphy Pipeline

This repository documents an end-to-end pipeline for learning personalized
Chinese handwriting trajectories from style references and robot recordings,
then converting generated trajectories for CalliRewrite / MuJoCo execution.

The pipeline connects three codebases:

```text
franka-handeye-calibration  ->  SDT  ->  CalliRewrite
data capture / filtering        generation      simulation / execution
```

![Pipeline overview](docs/assets/overview.png)

## Overview

The system extends SDT from 2D online handwriting generation to robot-oriented
trajectory generation. In addition to the original SDT trajectory output, the
decoder can optionally predict a `delta_z` channel:

```text
original SDT output:
  [MDN trajectory params, pen-state logits] = 123 dims

extended output:
  [MDN trajectory params, pen-state logits, delta_z] = 124 dims
```

The generated trajectory is supervised by two complementary objectives:

- **Trajectory supervision**: SDT's original MDN negative log-likelihood and
  pen-state classification losses.
- **Image supervision**: a PyTorch differentiable renderer converts predicted
  trajectories into raster images and compares them with target renderings.
- **Delta-z supervision**: optional direct regression for robot height changes.

In the renderer, `dx` and `dy` determine where the stroke goes, while `delta_z`
controls stroke width / contact strength in the rendered image.

## Repository Layout

```text
.
├── franka-handeye-calibration/
│   ├── data/recordings/                 # raw Franka handwriting JSON records
│   └── batch_estimate_pose_velocity.py   # optional Kalman filtering
│
├── SDT/
│   ├── build_franka_sdt_lmdb.py          # build SDT LMDB from Franka JSON
│   ├── train.py                          # full SDT training with image + dz losses
│   ├── train_decoder_only.py             # decoder-only fine-tuning
│   ├── user_generate.py                  # generate online trajectories
│   ├── sdt_generated_to_mujoco_npz.py    # convert SDT trajectories to CalliRewrite NPZ
│   ├── models/differentiable_renderer.py # PyTorch differentiable renderer
│   └── SDT_TO_CALLIREWRITE_README.md      # detailed workflow notes
│
└── CalliRewrite/
    └── mujoco_sim/                       # MuJoCo simulation and execution tools
```

## End-to-End Pipeline

```text
1. Capture robot handwriting
   franka-handeye-calibration/data/recordings/*.json

2. Optionally filter robot trajectories
   x_m, y_m, z_m -> filtered_x_m, filtered_y_m, filtered_z_m

3. Build SDT-compatible LMDB
   JSON -> SDT/data/FRANKA_DECODER/CASIA_CHINESE

4. Train or fine-tune SDT
   style image encoder + content encoder + trajectory decoder

5. Generate online handwriting trajectories
   style references + target characters -> SDT online trajectories

6. Convert generated trajectories to CalliRewrite NPZ
   SDT LMDB -> CalliRewrite final_npz format

7. Simulate / execute
   CalliRewrite MuJoCo or robot controller
```

## Data Format

Franka JSON recordings should contain samples and stroke boundaries:

```text
samples[*].filtered_x_m
samples[*].filtered_y_m
samples[*].filtered_z_m
strokes[*].start_sample_index
strokes[*].end_sample_index
character
```

When building the SDT dataset, each LMDB coordinate sequence is stored as:

```text
[x, y, z, pen_down, pen_lift, pen_end]
```

The SDT loader converts it to relative coordinates:

```text
[dx, dy, dz, pen_down, pen_lift, pen_end]
```

For compatibility with the original SDT decoder, training internally splits
the sequence:

```text
[dx, dy, pen_down, pen_lift, pen_end] -> original SDT trajectory loss
dz                                    -> delta-z regression and rendering
```

## Build the Franka SDT Dataset

First, optionally filter raw Franka recordings:

```bash
cd franka-handeye-calibration
python batch_estimate_pose_velocity.py data/recordings \
  --output-dir data/recordings_kalman \
  --suffix _kalman
```

Then build the SDT-compatible dataset:

```bash
cd ../SDT
python build_franka_sdt_lmdb.py \
  ../franka-handeye-calibration/data/recordings_kalman \
  --output-root data/FRANKA_DECODER \
  --source-casia data/CASIA_CHINESE \
  --writer-name franka_writer \
  --x-key filtered_x_m \
  --y-key filtered_y_m \
  --z-key filtered_z_m \
  --overwrite
```

If labels are stored in filenames instead of JSON `character` fields, add:

```bash
--label-from-filename --first-filename-char
```

## Train Full SDT with Image and Delta-Z Supervision

```bash
cd SDT
python train.py \
  --pretrained_model model_zoo/checkpoint-iter199999.pth \
  --cfg configs/CHINESE_CASIA.yml \
  --data_path data/FRANKA_DECODER \
  --output_dir Saved_FullSDT \
  --lr 0.00001 \
  --batch_size 8 \
  --max_iter 20000 \
  --snapshot_iters 1000 \
  --validate_iters 1000 \
  --log franka_full_sdt_delta_z \
  --predict_delta_z \
  --image_loss_weight 0.05 \
  --image_loss_type mse \
  --image_sigma 1.25 \
  --image_padding 5 \
  --image_delta_z_min 0.5 \
  --image_delta_z_max 2.0 \
  --delta_z_loss_weight 1.0
```

The training loss is:

```text
loss =
  pen_loss
  + nce_loss_writer
  + nce_loss_glyph
  + image_loss_weight * image_loss
  + delta_z_loss_weight * delta_z_loss
```

When `--predict_delta_z` is enabled, old SDT checkpoints remain mostly
compatible. Only the final `EmbtoSeq.fc_2` layer is skipped because the output
dimension changes from 123 to 124.

## Generate Trajectories

```bash
cd SDT
python user_generate.py \
  --pretrained_model Saved_FullSDT/CHINESE_CASIA/franka_full_sdt_delta_z-*/model/checkpoint-iter19999.pth \
  --style_path data/FRANKA_DECODER/CASIA_CHINESE/test_style_samples/franka_writer.pkl \
  --num_style_imgs 15 \
  --chars "毕业快乐" \
  --store_type online \
  --dir Generated/FrankaDeltaZ_Text
```

Preview generated trajectories:

```bash
python visualize_online_gif.py \
  --input Generated/FrankaDeltaZ_Text \
  --output Generated/FrankaDeltaZ_Text/gif \
  --num all
```

## Convert to CalliRewrite / MuJoCo NPZ

```bash
cd SDT
python sdt_generated_to_mujoco_npz.py \
  --input Generated/FrankaDeltaZ_Text \
  --output ../CalliRewrite/mujoco_sim/final_npz_franka_delta_z \
  --final-npz
```

The output directory contains:

```text
uXXXX.npz
char_to_npz.json
```

These files can be consumed by CalliRewrite's MuJoCo simulation tools.

## Run CalliRewrite Simulation

```bash
cd CalliRewrite/mujoco_sim
python mujoco_simulator_v2.py \
  --npz-dir final_npz_franka_delta_z \
  --text "毕业快乐"
```

Use the simulator-specific arguments in `CalliRewrite/mujoco_sim` for rendering,
recording, or robot execution.

## External Dependencies

`CalliRewrite/makemeahanzi` is not included in this repository. It should point
to the original Make Me a Hanzi project:

```bash
cd CalliRewrite
git clone https://github.com/skishore/makemeahanzi.git
```

This keeps large static Hanzi graphics data out of the fork and preserves the
original project attribution.

## Repositories

This pipeline is split across three repositories. The links below point to the
branches used by this workflow:

| Module | Repository / Branch | Role |
| --- | --- | --- |
| Capture | [Grrrls1/FrankaCalligraphy `main`](https://github.com/Grrrls1/FrankaCalligraphy/tree/main) | Franka handwriting capture, hand-eye calibration, and trajectory filtering. |
| Generation | [Grrrls1/SDT `franka-delta-z-renderer`](https://github.com/Grrrls1/SDT/tree/franka-delta-z-renderer) | SDT fork with Franka LMDB building, differentiable rendering, and delta-z trajectory training. |
| Simulation / Execution | [Grrrls1/CalliRewrite `sdt-franka-integration`](https://github.com/Grrrls1/CalliRewrite/tree/sdt-franka-integration) | CalliRewrite fork for SDT NPZ conversion, MuJoCo simulation, and robot execution integration. |

## Notes on Publishing to GitHub

This project can be published in either of two ways:

1. **Monorepo**: upload the three folders together in one repository:

   ```text
   franka-handeye-calibration/
   SDT/
   CalliRewrite/
   README.md
   docs/assets/overview.png
   ```

2. **Three repositories plus a workflow README**: publish the three projects as
   separate repositories and keep this README in a fourth small documentation
   repository.

For reproducibility, avoid committing large generated artifacts:

```text
SDT/Generated/
SDT/Saved*/
SDT/model_zoo/*.pth
CalliRewrite/mujoco_sim/final_npz*/
franka-handeye-calibration/data/recordings*/
```

Instead, document download links or release assets for checkpoints and datasets.

## Acknowledgements

This workflow builds on:

- SDT for style-disentangled online handwriting generation.
- Franka hand-eye calibration and robot recording utilities.
- CalliRewrite for trajectory conversion, MuJoCo simulation, and execution.
