# FBAnimeGAN on MLU590

FBAnimeGAN generates full-body anime characters at 512 × 1024. The MLU port converts the publisher's ONNX mapping and synthesis graphs to PyTorch and runs both in FP32. It shares the A100 seed sequence, truncation and noise settings. [Checkpoint](https://huggingface.co/skytnt/fbanime-gan/tree/79c6af6b789fb18533eb9885fc21680ee29d235e)

## Inference

From the repository root, run the launcher with the shared MLU590 image. The launcher downloads the pinned ONNX checkpoints and verifies their SHA-256 digests.

```sh
bash tianyi/platforms/MLU_590/fbanime_gan/run.sh --output-dir /outputs/fbanime_gan
```

## Evaluation

The evaluation generates 100 images and compares them to 99 Creative Commons anime illustrations. TorchMetrics extracts Inception features on MLU, then computes KID and FID on the CPU. The archived MLU590 KID was **0.17424187**. [Reference protocol](../../../../evaluation/cc_anime_images/README.md)

```sh
python3 evaluation/cc_anime_images/evaluate_MLU590.py --model fbanime_gan
```
