# OmniDreams on CMHT

OmniDreams generates 29 frames for each of 15 windows from the
[CMHT dusk drive](https://macdrive.mcmaster.ca/d/2d54f23bc41f48bd9a2d/files/?p=%2Fdrive_dusk_clear_0.zip&dl=1).
Each window starts with a front camera image. Ludus renders 29 condition
images from the annotated 3D boxes using a fixed camera. VBench-I2V compares
each video with the initial image and measures consistency across frames.
DINO scores the subject and DreamSim scores the background.

## A100

The [A100 evaluation](../../tianyi/models/omnidreams/README.md) downloads
the selected frames and labels, renders the boxes and scores the videos.

```sh
GPU_ID=0 python3 -m evaluation.cmht_omnidreams.evaluate
```

## MUXI_C500

Reuse `inputs/` and `requests.jsonl` from the A100 evaluation. To prepare
only those files, run the following command on a CUDA host with the
[A100 image](../../dockerfiles/Dockerfile_a100_cu124). Ludus requires CUDA.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/omnidreams/cmht15" GPU_ID=0 \
  bash scripts/run_a100.sh a100-cu124-omnidreams python -m evaluation.cmht_omnidreams._dataset
```

Make that directory available at `outputs/omnidreams/cmht15` on the
[C500 host](../../tianyi/platforms/MUXI_C500/omnidreams/README.md) or
pass its path with `--data-dir`. Both runs use seeds 42–56.

```sh
python3 -m evaluation.cmht_omnidreams.evaluate_MUXIC500
```

C500 writes the videos and `metrics.json` to `outputs/omnidreams/cmht15-c500`.
Both judges run on CPU. The file contains the mean subject and background
scores and both scores for each seed. Use the subject score for the original
CMHT comparison and report the background score separately.

## Ascend 910B

Use the A100 Ludus renderer to prepare the same 15 windows from the CMHT download above.

```bash
python3 -m evaluation.cmht_omnidreams.evaluate --prepare-only --output-dir outputs/omnidreams/cmht15-ascend910b
```

Copy that directory to the same path on the 910B host. Generate the clips and score them with DINO and DreamSim on CPU.

```bash
python3 -m evaluation.cmht_omnidreams.evaluate_ascend910b
```

The comparison uses `vbench_i2v_subject_proxy` in `metrics.json`. The file also includes the background score and per-window results.
