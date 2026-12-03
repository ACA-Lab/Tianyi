# Phantasma Anime

The A100 run applied Phantasma Anime to SDXL Base 1.0 at the default LoRA scale. It used 512 × 512 output, FP16, Euler sampling, 50 steps, guidance 7.5 and a CPU noise generator. [Adapter](https://huggingface.co/alvdansen/phantasma-anime/tree/33903adfa2118d48b30c6048242a27cfe1c60168)

```sh
bash tianyi/models/phantasma_anime/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/phantasma_anime/bench.png
python3 evaluation/geneval/evaluate.py --model phantasma_anime
```

GenEval accepted 74/80 single-object images and 9/20 two-object images. The category mean was **0.6875**. [Evaluation](../../../evaluation/geneval)
