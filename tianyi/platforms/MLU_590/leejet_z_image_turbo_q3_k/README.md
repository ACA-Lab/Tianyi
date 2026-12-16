# Leejet Z-Image-Turbo Q3_K on MLU590

[Leejet's Q3_K checkpoint](https://huggingface.co/leejet/Z-Image-Turbo-GGUF) stores the Z-Image-Turbo denoiser in GGUF format. The [A100 workflow](../../../models/leejet_z_image_turbo_q3_k/workflow.json) generates a 512 × 512 image in 50 Euler steps with the simple schedule and CFG 7.5.

## Inference

The launcher downloads the [pinned checkpoint, Qwen3 encoder and VAE](../../../models/leejet_z_image_turbo_q3_k/config.json) from Hugging Face. ComfyUI prepares the initial noise on the CPU. The MLU runs the denoiser and text encoder in FP16 and decodes the image in BF16.

```sh
bash tianyi/platforms/MLU_590/leejet_z_image_turbo_q3_k/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images on the MLU and scores them on the CPU. The reported score averages accuracy on the 80 single-object and 20 two-object prompts.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model leejet_z_image_turbo_q3_k
```
