# HunyuanImage 2.1 FP8 on Ascend 910B

The runner downloads [HunyuanImage 2.1](https://huggingface.co/tencent/HunyuanImage-2.1), Qwen and ByT5 from Hugging Face and [Glyph-SDXL-v2](https://modelscope.cn/models/AI-ModelScope/Glyph-SDXL-v2) from ModelScope. The [upstream pipeline](https://github.com/Tencent-Hunyuan/HunyuanImage-2.1) runs 50 steps and 4 refinement steps at 2048×2048. The seed controls both initial latents. VAE sampling and augmentation can still vary.

```sh
tianyi/platforms/Ascend_910B/hunyuanimage21/run.sh --prompt "a photo of a bench" --seed 42 --output /outputs/hunyuanimage.png
python3 -m evaluation.geneval.evaluate_ascend910b --model hunyuanimage21
```

On the first 100 [GenEval](https://github.com/djghosh13/geneval) prompts, the mean category accuracy was **0.91875** (A100 **0.88125**).
