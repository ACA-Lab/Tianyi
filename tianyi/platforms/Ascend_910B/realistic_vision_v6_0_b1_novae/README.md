# Realistic Vision V6.0 B1 on Ascend 910B

[Realistic Vision V6.0 B1](https://huggingface.co/SG161222/Realistic_Vision_V6.0_B1_noVAE/tree/9a857a696b9aabbf509073e0aa55ec8200b6ef7d) uses the [MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse). It generates 512 × 512 images in 32 DPM++ steps with Karras sigmas.

```bash
bash tianyi/platforms/Ascend_910B/realistic_vision_v6_0_b1_novae/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.6875**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model realistic_vision_v6_0_b1_novae
```
