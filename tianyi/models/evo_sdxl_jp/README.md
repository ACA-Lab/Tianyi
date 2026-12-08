# EvoSDXL-JP v1

Generate an image on one A100. The first run downloads the source checkpoints from Hugging Face and ModelScope, then runs the two-stage merge on CPU before moving the FP16 pipeline to CUDA. [Japanese SDXL components](https://modelscope.cn/models/stabilityai/japanese-stable-diffusion-xl/files?Revision=22fbc83c8c7176d6138581acba5088f0aaa954a1)

```sh
bash tianyi/models/evo_sdxl_jp/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/evo_sdxl_jp/bench.png
```

The loader follows Sakana AI's two-stage merge. It fuses the Lightning LoRA between stages and loads the Japanese text encoder into the first CLIP slot. The archived GenEval run generated 512 × 512 images using 50 trailing Euler steps, guidance 7.5, an empty negative prompt and a CPU random generator. [Author's merge recipe](https://huggingface.co/SakanaAI/EvoSDXL-JP-v1/blob/fa559b161e2842a6a2d96a233618361d26fc6b77/evosdxl_jp_v1.py) · [Checkpoints, merge coefficients and sampling parameters](config.json)

Run the full 100-prompt evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model evo_sdxl_jp
```

The archived detector marked 52/80 single-object and 3/20 two-object images correct. The mean category accuracy is **0.4**. [GenEval protocol](../../../evaluation/geneval/README.md)
