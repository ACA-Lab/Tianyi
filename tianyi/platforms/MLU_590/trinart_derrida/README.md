# TrinArt Derrida Characters v2 on MLU590

TrinArt Derrida is a Stable Diffusion checkpoint for anime character illustrations.
It uses the VAE bundled with the checkpoint. The text encoder, U-Net and VAE run
in FP16 on MLU590.

## Inference

Run from the repository root. The first run downloads
[derrida_final.ckpt](https://huggingface.co/naclbit/trinart_derrida_characters_v2_stable_diffusion/tree/8be0b8a638c17ed3820e5026928c26fa0d75f85e).
The [A100 configuration](../../../models/trinart_derrida/config.json) sets
512 × 512 pixels, 50 PNDM steps and guidance 7.5. Both platforms generate
the initial noise on the CPU.

```bash
bash tianyi/platforms/MLU_590/trinart_derrida/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model trinart_derrida
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141.
The CPU scorer accepted 69 of 80 single-object images and 6 of 20 two-object images.
The mean of the two accuracies was **0.58125** on MLU590 and **0.60625** on A100.
