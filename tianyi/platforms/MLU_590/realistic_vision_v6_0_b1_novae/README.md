# Realistic Vision V6.0 B1 noVAE on MLU590

Realistic Vision V6.0 B1 noVAE is a text-to-image model based on Stable Diffusion 1.5. The shared MLU590 image downloads the pinned model and the separate `sd-vae-ft-mse` checkpoint from Hugging Face. Both platforms use FP16, 32 DPM++ 2M Karras steps, guidance 7 and the same fixed negative prompt at 512 × 512. [Checkpoint and settings](../../../models/realistic_vision_v6_0_b1_novae/config.json)

```sh
bash tianyi/platforms/MLU_590/realistic_vision_v6_0_b1_novae/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/realistic_vision_v6_0_b1_novae/bench.png
```

On the 100-prompt GenEval subset, MLU590 scored **0.71250** and A100 scored **0.68750**. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model realistic_vision_v6_0_b1_novae
```
