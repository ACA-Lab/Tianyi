# Z-Image De-Turbo on Ascend 910B

[Z-Image De-Turbo](https://huggingface.co/ostris/Z-Image-De-Turbo) uses the text encoder and VAE from [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo). It runs 24 steps at 512 × 512 with guidance 2.5.

```bash
bash tianyi/platforms/Ascend_910B/z_image_de_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.95**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model z_image_de_turbo
```
