# HyperMotion on X-Dance

The evaluator downloads [15 reference images and pose videos](https://huggingface.co/datasets/MCG-NJU/X-Dance) with their captions. Both platforms use the same [pairs](../xdance_video_control/pose_fixtures.json) and seeds 42–56.

## A100

~~~sh
scripts/run_a100.sh a100-cu117-vbench-cpu python -m evaluation.hypermotion_xdance.evaluate --prepare-only
tianyi/models/hypermotion/run.sh --requests /outputs/requests.jsonl
scripts/run_a100.sh a100-cu117-vbench python -m evaluation.hypermotion_xdance.evaluate
~~~

## MetaX C500

~~~sh
python3 -m evaluation.hypermotion_xdance.evaluate_MUXIC500
~~~

The C500 run writes the clips and `scores.json` to `outputs/hypermotion/xdance-muxic500`. To score an existing run, pass `--score-only` and its `--output-dir`.

## Scoring

Each video must decode to 32 frames. The VBench-I2V subject metric uses [DINO](https://huggingface.co/dc-ai/vbench_pretrained_models) to compare the subject with the reference image and across frames. The result is the mean over all 15 clips. This metric does not measure pose accuracy.
