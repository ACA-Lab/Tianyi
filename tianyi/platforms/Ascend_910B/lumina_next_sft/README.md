# Lumina-Next SFT on Ascend 910B

Accept the [Gemma 2B terms](https://huggingface.co/google/gemma-2b) and use a Hugging Face token with access. The runner downloads Gemma, [Lumina-Next SFT](https://huggingface.co/Alpha-VLLM/Lumina-Next-SFT) and the [SDXL VAE](https://huggingface.co/stabilityai/sdxl-vae).

Generate a 1024 × 1024 image with 60 Euler steps and guidance 4.

```bash
bash tianyi/platforms/Ascend_910B/lumina_next_sft/run.sh \
    --prompt "A wooden bench under a cherry tree" --seed 42 --output /outputs/bench.png
```

Run the [GenEval](../../../../evaluation/geneval/) subset.

```bash
python -m evaluation.geneval.evaluate_ascend910b --model lumina_next_sft
```
