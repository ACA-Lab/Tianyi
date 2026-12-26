# FastGAN Fauvism on MLU590

[FastGAN Few-Shot Fauvism](https://huggingface.co/huggan/fastgan-few-shot-fauvism-still-life) generates 1024 × 1024 still lifes from random noise. The shared HugGAN generator downloads the pinned FP32 checkpoint from Hugging Face. It takes a seed and needs no text prompt.

## Inference

```bash
bash tianyi/platforms/MLU_590/fastgan_fauvism/run.sh --seed 42 --count 1 --output-dir /outputs/fauvism
```

The first image is saved as `outputs/fauvism/0000.png`. Each subsequent image increments the seed by one.

## Evaluation

```bash
python3 evaluation/fauvism_kid/evaluate_MLU590.py --model fastgan_fauvism
```

The evaluator generates 100 images with seeds 42–141 and downloads the [11 reference paintings](../../../../evaluation/fauvism_kid/references.json) from their public collections. Inception-v3 extracts features on MLU590. The KID estimate in `outputs/fastgan_fauvism/metrics.json` is sensitive to the small reference set.
