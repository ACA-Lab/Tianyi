# Wan2.2 I2V A14B MoE Distill on MetaX C500

[LightX2V](https://huggingface.co/lightx2v/Wan2.2-I2V-A14B-Moe-Distill-Lightx2v)
animates a still image with two distilled Wan2.2 experts. The high-noise
expert runs the first two DMD2 steps and the low-noise expert runs the last
two. C500 uses the [A100 settings](../../../models/wan22_i2v_moe_distill_lightx2v/config.json)
with BF16 weights, SDPA, guidance 1 and shift 5.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Place the [shared math tables](../ctm_lsun_bedroom/README.md#inference) in `outputs/`. The first run downloads the
[Wan2.2 base components](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B)
and both experts from Hugging Face.

Example input · [bear.jpg](../../../models/wan22_i2v_moe_distill_lightx2v/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan22_i2v_moe_distill_lightx2v/run.sh \
  --image /workspace/tianyi/models/wan22_i2v_moe_distill_lightx2v/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan22_i2v_moe_distill_lightx2v/sample.mp4
```

## Evaluation

The [VBench I2V evaluator](../../../../evaluation/vbench_i2v/README.md)
uses 15 square reference images and seeds 42–56. LightX2V respects the
input aspect ratio, producing 81 frames at 960 × 960 and 16 fps for each
reference. The score is the mean of ten VBench I2V dimensions.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_i2v_moe_distill_lightx2v
```
