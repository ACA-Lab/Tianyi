# Fashion-MNIST DDPM on MLU590

This [unconditional DDPM](https://huggingface.co/utsavnandi/fashion-mnist-ddpm-32px-5000_steps) samples grayscale clothing images from noise. The A100 and MLU590 runs use the same FP16 U-Net, 50 steps of the linear noise schedule and a CPU random generator seeded per image. The U-Net and denoising run on the MLU.

## Inference

From the repository root, use the shared MLU590 image. The first run downloads the checkpoint from Hugging Face and writes a 512 × 512 image to `outputs/sample.png`.

```sh
bash tianyi/platforms/MLU_590/fashion_mnist_ddpm_5000/run.sh --seed 42 --output /outputs/sample.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model fashion_mnist_ddpm_5000
```

GenEval generates 100 images with seeds 42–141 and scores them on CPU. The prompts are used only for scoring because the model takes no text input. Results are written to `outputs/fashion_mnist_ddpm_5000/geneval100-mlu590/geneval_metrics.json`.
