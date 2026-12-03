# Fashion-MNIST DDPM (5,000 training steps)

The [checkpoint](https://huggingface.co/utsavnandi/fashion-mnist-ddpm-32px-5000_steps/tree/3ab70c842cdda019570756e8d606718c8cd1f67b) is trained on 32 × 32 Fashion-MNIST images. The A100 reproduction samples one 512 × 512 grayscale image per seed using FP16 U-Net inference and 50 spaced DDPM steps from the original 1,000-step linear beta schedule.

```sh
bash tianyi/models/fashion_mnist_ddpm_5000/run.sh --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate.py --model fashion_mnist_ddpm_5000
```

All 100 [GenEval](../../../evaluation/geneval/) requests produced images. The model does not take text as input, so the evaluation uses prompts only for scoring. Both category accuracies and the overall score were **0.0**.
