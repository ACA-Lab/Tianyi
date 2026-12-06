# DDPM MNIST on MLU590

This unconditional diffusion model generates 28 × 28 handwritten digits. It uses an FP32 U-Net, the published DDPM scheduler and 25 denoising steps. The inference script downloads the pinned checkpoint from Hugging Face and draws noise from a seeded MLU generator. [Checkpoint](https://huggingface.co/1aurent/ddpm-mnist/tree/e6ee37a720cd5c9b48fa5be809e5926f49f38246)

```bash
bash tianyi/platforms/MLU_590/ddpm_mnist/run.sh --seed 42 --count 1 --output-dir /outputs/ddpm_mnist
```

Prepare the scoring classifier once on an A100. This command downloads the official MNIST training split, trains for five epochs and verifies the resulting tensors against the archived classifier.

```bash
scripts/run_a100.sh a100-cu124-py310 env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    python3 -m evaluation.mnist_kid.fit_classifier --output /outputs/ddpm_mnist/kid100_mlu590/classifier.pt
```

Copy `classifier.pt` to the same path under `outputs/` on the MLU machine, then run

```bash
python3 evaluation/mnist_kid/evaluate_MLU590.py --model ddpm_mnist
```

The evaluation generates 100 images with seeds 42–141 and uses that classifier on MLU590 to score them against the official MNIST test split. It writes the images and custom MNIST-feature KID to `outputs/ddpm_mnist/kid100_mlu590/`. The verified scores were 65.6330 on MLU590 and 62.8594 on A100. [Scoring protocol](../../../../evaluation/mnist_kid/README.md)
