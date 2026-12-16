# Z-Image on MLU590

[Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image/tree/04cc4abb7c5069926f75c9bfde9ef43d49423021) generates images from text. This entry uses the base model and the [A100 configuration](../../../models/z_image/config.json) for 720 × 1280 images, 50 Euler steps, flow shift 6 and guidance 4.

## Inference

The first run downloads the checkpoint from Hugging Face. The text encoder, transformer and VAE run in BF16 on the MLU. The CPU prepares the initial FP32 noise and applies the complex rotary embeddings.

If the shared cache already contains the [ChronoEdit tables](../chronoedit_14b/README.md), skip this step. Otherwise, run the following once on an A100 with PyTorch 2.6, CUDA 12.4 and NumPy. Copy `tianyi/a100-sincos` under `HF_HOME` to the same location on the MLU host if the caches are separate.

```sh
python3 -m scripts.build_mlu590_sincos
```

Run from the repository root on the MLU host with the shared MLU590 image.

```sh
bash tianyi/platforms/MLU_590/z_image/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141 and scores them with the CPU detector. The mean of the single-object and two-object accuracies was **0.975** on both MLU590 and A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model z_image
```
