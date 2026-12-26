# Wan2.1 I2V Step Distill on MetaX C500

The [LightX2V rank-64 LoRA](https://huggingface.co/lightx2v/Wan2.1-I2V-14B-480P-StepDistill-CfgDistill-Lightx2v)
animates a still image with [Wan2.1 I2V 14B](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P)
in four DMD2 steps. The C500 entry point uses PyTorch for modulation and shares
the [A100 configuration](../../../models/wan21_i2v_lightx2v_distill/config.json)
for BF16 inference, block offload, guidance 1, shift 5 and LoRA strength 1.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) from the
repository root. Set `MUXI_RENDER_DEVICE` to the assigned render node. Copy the
[shared A100 lookup table](../pyramid_flow_sd3/README.md#inference) to
`outputs/a100-trig.npz` for the initial noise. The first run downloads both checkpoints
from Hugging Face.

Example input · [bear.jpg](../../../models/wan21_i2v_lightx2v_distill/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan21_i2v_lightx2v_distill/run.sh \
  --image /workspace/tianyi/models/wan21_i2v_lightx2v_distill/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan21_i2v_lightx2v_distill/sample.mp4
```

## Evaluation

The [VBench I2V evaluator](../../../../evaluation/vbench_i2v/README.md)
uses 15 image and prompt pairs with seeds 42–56. Each square input produces
81 frames at 624 × 624 and 16 fps. The evaluator scores ten dimensions on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_i2v_lightx2v_distill
```
