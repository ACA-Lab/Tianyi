# Wan2.1 I2V FusionX Q6_K on MetaX C500

[FusionX Q6_K](https://huggingface.co/QuantStack/Wan2.1_I2V_14B_FusionX-GGUF)
animates a still image from a text description. The
[A100 workflow](../../../models/wan21_i2v_fusionx_q6_k/workflow.json)
uses eight DPM++ SDE steps with the beta schedule, guidance 1 and shift 2.
It produces 121 frames at 1024 × 576 and 24 fps.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the
GGUF model and the [Wan text encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1)
from Hugging Face.

Example input · [bear.jpg](../../../models/wan21_i2v_fusionx_q6_k/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/wan21_i2v_fusionx_q6_k/run.sh \
  --image /workspace/tianyi/models/wan21_i2v_fusionx_q6_k/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan21_i2v_fusionx_q6_k/sample.mp4
```

## Evaluation

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)
uses 15 image and prompt pairs with seeds 42–56. It scores all ten dimensions
on CPU and reports their mean.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_i2v_fusionx_q6_k
```
