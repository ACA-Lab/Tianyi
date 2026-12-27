# Basil Mix on Ascend 910B

The runner downloads the [Hugging Face checkpoint](https://huggingface.co/nuigurumi/basil_mix) and [MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse-original). It generates a 512 × 512 image with the [A100 settings](../../../models/basil_mix/config.json).

```bash
bash tianyi/platforms/Ascend_910B/basil_mix/run.sh --prompt 'A ruined tower above a misty valley' --seed 42 --output /outputs/basil_mix.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model basil_mix
```
