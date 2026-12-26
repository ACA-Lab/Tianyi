# Evo-Ukiyoe v1 on MetaX C500

[Evo-Ukiyoe](https://huggingface.co/SakanaAI/Evo-Ukiyoe-v1) generates images
in the style of Japanese woodblock prints. The [A100 loader](../../../models/evo_ukiyoe/infer.py)
merges four SDXL denoisers, loads a Japanese text encoder and fuses the LoRA at scale 1.

Run from the repository root with the [shared C500 image](../whitebox_cartoonizer/README.md).
Set `HF_TOKEN` for an account with access to
[Japanese SDXL](https://huggingface.co/stabilityai/japanese-stable-diffusion-xl).
The first run downloads the [pinned checkpoints](../../../models/evo_ukiyoe/config.json).

```sh
bash tianyi/platforms/MUXI_C500/evo_ukiyoe/run.sh \
  --prompt '富士山と桜の浮世絵。' --seed 42 --output /outputs/ukiyoe.png
```

Both platforms use FP16 denoising, 40 Euler steps, guidance 8 and an empty
negative prompt. The default output is 1024 × 1024.

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with CPU seeds 42–141. The detector runs on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model evo_ukiyoe
```
