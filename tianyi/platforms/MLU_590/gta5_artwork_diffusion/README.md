# GTA5 Artwork Diffusion on MLU590

[GTA5 Artwork Diffusion](https://huggingface.co/ItsJayQz/GTA5_Artwork_Diffusion/tree/8b4167875f77619910ae583af3f8080ef9db8c5c) generates illustrated scenes in the style of GTA V promotional artwork. The Hugging Face release includes a PyTorch text encoder and safetensors for the UNet and VAE.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/gta5_artwork_diffusion/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/gta5_artwork_diffusion/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/gta5_artwork_diffusion/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.61250** on MLU590 and **0.60625** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model gta5_artwork_diffusion
```
