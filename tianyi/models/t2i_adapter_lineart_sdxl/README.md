# TencentARC T2I Adapter Lineart SDXL

Generate images from a line map and a caption with the [TencentARC adapter](https://huggingface.co/TencentARC/t2i-adapter-lineart-sdxl-1.0/tree/5f1f33b049b96fa599f0aa3d77b31dbef5095e97) and [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0).

Example input · [lineart.png](lineart.png)

```bash
bash tianyi/models/t2i_adapter_lineart_sdxl/run.sh --image /workspace/tianyi/models/t2i_adapter_lineart_sdxl/lineart.png \
    --prompt "A wooden bench in a park" --seed 42 --output /outputs/lineart.png
```

```bash
python3 evaluation/coco_control/evaluate.py --model t2i_adapter_lineart_sdxl
```

The archived A100 run generated 512 × 512 images with 30 Euler ancestral steps, guidance 7.5 and adapter scale 0.8. The 25 COCO val2014 images use every fourth entry from the frozen 100-image set. [LineartDetector](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96) extracts maps from both the sources and outputs. Thresholding uses the source map's ink polarity. Mean F1 with a two-pixel tolerance was **0.39872247**.
