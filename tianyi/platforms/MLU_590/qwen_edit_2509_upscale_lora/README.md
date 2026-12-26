# Qwen Edit 2509 Upscale LoRA

This workflow uses the Q4_K_M Qwen-Image-Edit-2509 model with two [enhancement LoRAs][weights] and the eight-step Lightning adapter. It scales the source image to 0.3 MP for conditioning and 1 MP for the output branch. Sampling uses eight LCM steps with the beta schedule and CFG 1.

Example input · [bench-128.png](../../../models/qwen_edit_2509_upscale_lora/bench-128.png)

```bash
tianyi/platforms/MLU_590/qwen_edit_2509_upscale_lora/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2509_upscale_lora/bench-128.png \
  --prompt 'Sharpen the details of the wooden bench.' \
  --seed 42 --output /outputs/enhanced.png
```

The [ImgEdit evaluation](../../../../evaluation/imgedit/) downloads the 50-image subset and scores the results with ImgEdit Judge on MLU590.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_2509_upscale_lora
```

[weights]: https://huggingface.co/vafipas663/Qwen-Edit-2509-Upscale-LoRA/tree/d3a3442e0418cb5bfe5c0e2d8b5ad4f7a1b8f117
