# DDPM MNIST on MetaX C500

DDPM MNIST generates 28 × 28 handwritten digits without a text prompt. The
C500 launcher uses the same float32 weights, DDPM scheduler, 25 denoising
steps and CUDA seed as A100. The first run downloads the published
checkpoint. [Model weights](https://huggingface.co/1aurent/ddpm-mnist)

Run inference from the repository root with the shared MUXI C500 image.
The command writes `seed-42.png` to the output directory.

```sh
bash tianyi/platforms/MUXI_C500/ddpm_mnist/run.sh \
  --seed 42 --count 1 --output-dir /outputs/ddpm_mnist
```

The evaluator generates seeds 42–141 and scores them using the MNIST
classifier saved by the A100 evaluation. Both platforms use the official
MNIST test images and the same reference subsets.
[Dataset and classifier setup](../../../../evaluation/mnist_kid/README.md)

```sh
python3 -m evaluation.mnist_kid.evaluate_MUXIC500 \
  --classifier outputs/ddpm_mnist/kid100/classifier.pt
```
