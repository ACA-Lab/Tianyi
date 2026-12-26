# Unsloth Z-Image Q8_0 on MLU590

This is Unsloth's Q8_0 GGUF version of Tongyi's Z-Image text-to-image model. The runner uses pinned Hugging Face weights with native GGUF decoding, a BF16 denoiser, and an FP32 VAE. The shared ComfyUI graph generates 1024 × 1024 images with 50 Euler steps on the simple schedule and CFG 4. The verified MLU run used full model loading on one 80 GiB card. [Checkpoint](https://huggingface.co/unsloth/Z-Image-GGUF/tree/a84a5f4e7dcff6bc446c0a54a477a4a21aa800b0)

```sh
bash tianyi/platforms/MLU_590/unsloth_z_image_q8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/unsloth_z_image_q8/bench.png
```

The 100-image GenEval run scored **0.96875** on MLU590 and **0.96250** on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model unsloth_z_image_q8
```
