# Monetico on MLU590

[Monetico](https://huggingface.co/Collov-Labs/Monetico/tree/13db19e6858051bb3ec4eb375cf3605c0ff6ac51) turns a prompt into a grid of image tokens. The [Meissonic transformer](https://github.com/viiika/Meissonic/tree/a9de06ca8c02c467aec3da275605fc59380299e2) fills in the grid over 50 steps using a cosine masking schedule. The VQ decoder turns the tokens into a 512 × 512 image.

## Inference

Run from the repository root. The first run downloads the components listed in the [shared A100 configuration](../../../models/monetico/config.json). Both platforms use guidance 7.5 and an empty negative prompt.

```sh
bash tianyi/platforms/MLU_590/monetico/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/monetico/bench.png
```

The text encoder and transformer run in FP16 on MLU590. The decoder switches to FP32 on the same card. A CPU worker uses PyTorch 2.6 to sample tokens and returns the updated random generator state at each step, matching the A100 sampler.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model monetico
```

[GenEval](../../../../evaluation/geneval/README.md) generates one image per prompt with seeds 42–141 and runs the detector on CPU. MLU590 scored **0.78125** and A100 scored **0.80625**. Both passed 77 of 80 single-object prompts. They passed 12 and 13 of the 20 two-object prompts, respectively.
