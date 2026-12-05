# ARPG-XXL

Generate 256×256 ImageNet-class images on an A100 with CUDA 12.4. The [ARPG checkpoint](https://huggingface.co/hp-l33/ARPG) and the [LlamaGen VQ-16 decoder](https://huggingface.co/FoundationVision/LlamaGen) download from Hugging Face. The 64-step sampler uses guidance scale 4, temperature 1 and top-k 600.

```bash
tianyi/models/arpg/run.sh --class-id 207 --output-dir outputs/arpg
```

```bash
GPU_ID=0,1 python3 -m evaluation.arpg_imagenetv2.evaluate
```

The evaluation generates ten images per class with seed `42 + position` and scores them against all 10,000 [ImageNetV2 matched-frequency](https://huggingface.co/datasets/vaishaal/ImageNetV2) images. References are resized to 256×256 with bilinear interpolation. FID and KID use PyTorch FID InceptionV3 pool3 features. The archived FID was 30.11819047217687 and KID was 0.017520717035177102. Use `--score-only` to score existing outputs.
