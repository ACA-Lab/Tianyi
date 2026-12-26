# TencentARC T2I-Adapter Lineart SDXL

Generate a 512 × 512 image from a line map and a caption. The runner downloads
the [TencentARC adapter](https://huggingface.co/TencentARC/t2i-adapter-lineart-sdxl-1.0/tree/5f1f33b049b96fa599f0aa3d77b31dbef5095e97)
and the [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0).
It uses 30 Euler ancestral steps, guidance 7.5 and adapter strength 0.8.

Example input · [lineart.png](../../../models/t2i_adapter_lineart_sdxl/lineart.png)

```sh
bash tianyi/platforms/MLU_590/t2i_adapter_lineart_sdxl/run.sh \
  --image /workspace/tianyi/models/t2i_adapter_lineart_sdxl/lineart.png \
  --prompt 'A wooden bench in a park' \
  --seed 42 --output /outputs/lineart.png
```

```sh
python3 evaluation/coco_control/evaluate_MLU590.py --model t2i_adapter_lineart_sdxl
```

The benchmark uses 25 COCO val2014 images and scores the detected output lines
against the input maps with a two-pixel tolerance.
