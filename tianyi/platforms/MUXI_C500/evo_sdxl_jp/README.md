# EvoSDXL-JP v1 on MetaX C500

EvoSDXL-JP v1 is a text-to-image model with a Japanese text encoder.
The shared loader uses Sakana AI's two-stage UNet merge and fuses the
Lightning LoRA between stages. The archived evaluation used FP16
denoising, 512 × 512 images, 50 Euler steps with trailing timesteps,
guidance 7.5, an empty negative prompt and a CPU seed on both platforms.
[Author's merge recipe](https://huggingface.co/SakanaAI/EvoSDXL-JP-v1/blob/fa559b161e2842a6a2d96a233618361d26fc6b77/evosdxl_jp_v1.py) ·
[Japanese SDXL components](https://modelscope.cn/models/stabilityai/japanese-stable-diffusion-xl/files?Revision=22fbc83c8c7176d6138581acba5088f0aaa954a1) ·
[Source checkpoints](../../../models/evo_sdxl_jp/config.json)

Run from the repository root with the shared C500 image. The first run
downloads the pinned components and merges the UNet weights on CPU.

```sh
bash tianyi/platforms/MUXI_C500/evo_sdxl_jp/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/evosdxl-jp.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100. Mean
category accuracy was 0.40000 on A100 and 0.40625 on C500.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model evo_sdxl_jp
```
