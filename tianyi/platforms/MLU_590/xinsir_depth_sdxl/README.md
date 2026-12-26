# Xinsir Depth SDXL on MLU590

The model uses a MiDaS depth map to guide image generation from a caption. DPT Hybrid estimates depth in FP32 and resizes the map to 512 × 512 before normalization. SDXL samples a 1024 × 1024 image in FP16 with 20 Euler steps, guidance 6.5 and control strength 0.8. [ControlNet](https://huggingface.co/xinsir/controlnet-depth-sdxl-1.0/tree/961552fa2913e3aa82cdfb32cb51bf182d95207c) · [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0/files?Revision=3bc892782d6062ef9e880390ee8b2d5d69273f38)

Example input · [bench.jpg](../../../models/xinsir_depth_sdxl/bench.jpg)

```sh
bash tianyi/platforms/MLU_590/xinsir_depth_sdxl/run.sh \
  --image /workspace/tianyi/models/xinsir_depth_sdxl/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

GenEval pairs 100 prompts with depth maps from class-matched COCO val2014 references.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model xinsir_depth_sdxl
```
