# SCAIL-2 SAT X-Dance evaluation

Both platforms use the same 15 [X-Dance](https://huggingface.co/datasets/MCG-NJU/X-Dance)
pairs, SAM2 masks, and seeds 42–56. The evaluator checks for 33 frames per
clip and averages the ten VBench I2V dimensions with a static camera target.

```sh
GPU_ID=0,1 python3 -m evaluation.scail2_sat_xdance.evaluate
```

On MetaX C500, use the [shared image](../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICES` to two allocated render nodes.

```sh
python3 -m evaluation.scail2_sat_xdance.evaluate_MUXIC500
```
