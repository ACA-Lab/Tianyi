# DDPM MNIST

This unconditional diffusion model generates 28 × 28 handwritten digits from noise. It uses a float32 U-Net, the scheduler shipped with the checkpoint, 25 denoising steps and a CUDA random generator. The pinned files are downloaded from Hugging Face. [Model card](https://huggingface.co/1aurent/ddpm-mnist/tree/e6ee37a720cd5c9b48fa5be809e5926f49f38246)

From the repository root on an A100 Docker host:

```bash
bash tianyi/models/ddpm_mnist/run.sh --seed 42 --count 1 --output-dir outputs/ddpm_mnist
```

The image is saved as `seed-42.png`. The archived evaluation used seeds 42 through 141 and scored **62.8594336770474** on the custom MNIST feature KID. [Evaluation script](../../../evaluation/mnist_kid/evaluate.py)
