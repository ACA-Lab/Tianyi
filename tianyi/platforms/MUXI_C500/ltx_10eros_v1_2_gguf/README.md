# LTX 2.3 10Eros v1.2 GGUF on MetaX C500

[10Eros v1.2 GGUF](https://huggingface.co/vantagewithai/LTX2.3-10Eros-1.2-GGUF)
animates a still image from a text prompt. The
[workflow](../../../models/ltx_10eros_v1_2_gguf/workflow.json)
uses the published Q4_K_M denoiser.
It generates 97 frames at 576 × 320 and saves an MP4 at 24 fps.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the
[model files](../../../models/ltx_10eros_v1_2_gguf/config.json)
from Hugging Face on first use.

Example input · [bear.jpg](../../../models/ltx_10eros_v1_2_gguf/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ltx_10eros_v1_2_gguf/run.sh \
  --image /workspace/tianyi/models/ltx_10eros_v1_2_gguf/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image
and prompt pairs with seeds 42–56. Both platforms use 30 Euler ancestral
CFG++ steps and guidance 4. The ten video scores exclude audio.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx_10eros_v1_2_gguf
```
