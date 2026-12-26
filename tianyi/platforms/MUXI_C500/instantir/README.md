# InstantIR on MetaX C500

[InstantIR](https://github.com/instantX-research/InstantIR) restores
degraded images with an SDXL model and a DINOv2 image encoder. The C500
runner uses the [A100 pipeline](../../../models/instantir/infer.py) with
30 DDPM steps, guidance 7 and the LCM previewer.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads [InstantIR](https://huggingface.co/InstantX/InstantIR)
and [DINOv2](https://huggingface.co/facebook/dinov2-large) from Hugging Face
and [SDXL](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)
from ModelScope.

Example input · [bench-blurred.png](../../../models/instantir/bench-blurred.png)

```sh
bash tianyi/platforms/MUXI_C500/instantir/run.sh \
  --image /workspace/tianyi/models/instantir/bench-blurred.png \
  --prompt 'Restore the photo and recover natural details.' \
  --output /outputs/restored.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images
and their original editing instructions. The Judge averages the three
ratings per image and divides the dataset mean by five.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model instantir
```
