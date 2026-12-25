# Phantasma Anime

[Phantasma Anime](https://huggingface.co/alvdansen/phantasma-anime/tree/33903adfa2118d48b30c6048242a27cfe1c60168) is an SDXL LoRA for anime illustrations. It uses SDXL Base 1.0 with 50 Euler steps, guidance 7.5 and 512 × 512 output. The preset uses LoRA scale 1.0 and the negative prompt `ugly, messy, bad` from the model card. The seed sets the initial noise on CPU. The A100 runs the diffusion pipeline in FP16.

## Inference

Run from the repository root. The first run downloads the pinned base and adapter from Hugging Face.

```bash
bash tianyi/models/phantasma_anime/run.sh --prompt 'a train crossing a bridge at sunrise' --seed 42 --output /outputs/phantasma_anime/sample.png
```

## Evaluation

[GenEval](../../../evaluation/geneval) uses the first 100 prompts with
seeds 42–141. The detector runs on CPU.

```bash
python3 evaluation/geneval/evaluate.py --model phantasma_anime
```
