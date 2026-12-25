# RainierMix on MLU590

[RainierMix](https://huggingface.co/Hemlok/RainierMix/tree/46f8c7f9d4fc343ed31cc3411cca43c65b78f3d9) is a Stable Diffusion 1.5 checkpoint. The runner loads the corrected V2.5 file from `Modified-Model/V2.5/RainierMix-V2.5.safetensors`. It uses the penultimate CLIP layer (`clip_skip=1`), 50 DDIM steps and guidance 7.5. The UNet and text encoder run in FP16 and the VAE decodes in FP32.

## Inference

The first run downloads the weights from Hugging Face. Run from the repository root to generate a 512 × 512 image.

```sh
bash tianyi/platforms/MLU_590/rainier_mix/run.sh --prompt 'A snowy mountain reflected in a lake' --seed 42 --output /outputs/example.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses all 553 prompts and CPU seeds 42–594. The score averages the accuracies of the six categories.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model rainier_mix --full
```
