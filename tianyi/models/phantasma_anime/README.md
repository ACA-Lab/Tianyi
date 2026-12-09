# Phantasma Anime

Phantasma Anime is a LoRA for generating anime illustrations with SDXL
Base 1.0. The A100 and C500 launchers use the same FP16 weights,
512 × 512 output, 50 Euler steps, guidance 7.5, and a CPU noise generator.
Both use the negative prompt from the model card examples.
[Model card and weights](https://huggingface.co/alvdansen/phantasma-anime/tree/33903adfa2118d48b30c6048242a27cfe1c60168)

```sh
bash tianyi/models/phantasma_anime/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/phantasma_anime/bench.png
```

Run the 100-prompt GenEval evaluation. The A100 run scored **0.600**
using the shared GenEval scoring pipeline. [Evaluation](../../../evaluation/geneval)

```sh
python3 evaluation/geneval/evaluate.py --model phantasma_anime
```
