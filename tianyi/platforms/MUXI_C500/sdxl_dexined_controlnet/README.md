# SDXL DexiNed ControlNet on MetaX C500

[SargeZT’s ControlNet](https://huggingface.co/SargeZT/controlnet-sd-xl-1.0-softedge-dexined/tree/8d5a5ada1875299b771016abc6fa583245095b21)
guides SDXL 1.0 with a soft edge map and a caption. The [A100 settings](../../../models/sdxl_dexined_controlnet/config.json)
use FP16, 30 Euler ancestral steps, guidance 7.5 and control strength 1 at
512 × 512. The original SDXL VAE upcasts for decoding.

## Inference

[Set up the shared C500 image](../whitebox_cartoonizer/README.md).
The first run downloads the ControlNet from Hugging Face and
[SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)
from ModelScope.

Example input · [soft-edges.png](../../../models/sdxl_dexined_controlnet/soft-edges.png)

```sh
bash tianyi/platforms/MUXI_C500/sdxl_dexined_controlnet/run.sh \
  --image /workspace/tianyi/models/sdxl_dexined_controlnet/soft-edges.png \
  --prompt 'A wooden bench in a park' \
  --seed 42 --output /outputs/dog.png
```

## Evaluation

The [COCO evaluation](../../../../evaluation/coco_control/README.md#dexined-soft-edges)
extracts edges from 25 photos and their generated images. Mean edge F1
within two pixels was **0.879125** on C500 and **0.878467** on A100.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model sdxl_dexined_controlnet
```
