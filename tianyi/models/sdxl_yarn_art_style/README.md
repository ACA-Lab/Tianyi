# SDXL Yarn Art Style

[SDXL Yarn Art Style](https://huggingface.co/Norod78/SDXL-YarnArtStyle-LoRA)
gives objects a yarn texture. The launcher downloads SDXL Base 1.0 and the
LoRA from Hugging Face. It appends ` Yarn art style` to the prompt and uses
`unfocused, blurry, grainy` as the negative prompt. Sampling runs in FP16 at
512 × 512 with 50 Euler steps and guidance 7.5.

## Inference

Run from the repository root. The seed controls the initial noise on CPU.
The diffusion pipeline runs on one A100.

```bash
bash tianyi/models/sdxl_yarn_art_style/run.sh --prompt 'a photo of a bench' \
    --seed 42 --output /outputs/sdxl_yarn_art_style/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval) generates one image for each of
the first 100 prompts with seeds 42–141. The detector runs on CPU.

```bash
python3 evaluation/geneval/evaluate.py --model sdxl_yarn_art_style
```
