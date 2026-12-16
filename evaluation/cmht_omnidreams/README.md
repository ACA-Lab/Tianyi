# OmniDreams on CMHT

OmniDreams generates 29 frames for each of 15 windows from the
[CMHT dusk drive](https://macdrive.mcmaster.ca/d/2d54f23bc41f48bd9a2d/files/?p=%2Fdrive_dusk_clear_0.zip&dl=1).
Each window starts with a front camera image. Ludus renders 29 condition
images from the annotated 3D boxes using a fixed camera. The score measures
how well the generated subjects resemble the initial image across frames.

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
The CPU runs the VBench-I2V DINO subject judge. The mean was 0.984990 on
C500 and 0.984014 on A100. The A100 run also reports DreamSim background
consistency. The C500 evaluation covers DINO only.
