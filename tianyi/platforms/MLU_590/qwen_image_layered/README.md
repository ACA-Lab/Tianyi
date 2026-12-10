# Qwen-Image-Layered on MLU590

[Qwen-Image-Layered](https://huggingface.co/Qwen/Qwen-Image-Layered/tree/8f0ca708dfff6ba1dd5f2d85d78f8c108a040bcf) decomposes a source image into four RGBA layers. The entry uses the original BF16 weights and captioner, 50 denoising steps, true CFG 4.0 and a resolution target of 640. The text encoder stays on the MLU while the denoiser and VAE use sequential offload.

## Inference

```sh
bash tianyi/platforms/MLU_590/qwen_image_layered/run.sh --image inputs/photo.jpg --seed 42 --output /outputs/photo-layers
```

## Evaluation

```sh
python3 evaluation/pie_layer_reconstruction/evaluate_MLU590.py --model qwen_image_layered
```

The evaluator downloads the pinned PIE-Bench split, checks the 100 source image hashes and reports reconstruction MAE, RMSE and PSNR after compositing the layers over white.
