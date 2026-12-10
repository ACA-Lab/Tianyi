# InstantIR

Example input · [bench-blurred.png](bench-blurred.png)

```sh
tianyi/models/instantir/run.sh --image /workspace/tianyi/models/instantir/bench-blurred.png \
  --prompt "Restore the photo and recover natural details." --output /outputs/restored.png
```

InstantIR runs on one A100 with an SDXL base, DINOv2 image encoder and its pretrained adapter, aggregator and previewer. The launcher uses the pinned author pipeline. [Source](https://github.com/instantX-research/InstantIR) · [Weights](https://huggingface.co/InstantX/InstantIR) · [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)

```sh
python3 -m evaluation.imgedit.evaluate --model instantir
```

Archived run M000900-edit-11 used the 50 ImgEdit images and their original instructions, with 30 denoising steps, guidance 7 and the LCM previewer. The ImgEdit Judge averaged **2.43/5 (0.486)**. [ImgEdit evaluation](../../../evaluation/imgedit/)
