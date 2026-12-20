# JiT-B FD-SIM on MetaX C500

JiT-B FD-SIM generates a 256 × 256 image from an ImageNet class label in
one Euler step. C500 uses the A100 sampler with BF16 autocast and guidance 1.

## Inference

Follow the [C500 setup](../README.md#setup) for one GPU. Set `HF_TOKEN` with
access to the [bs1024 checkpoint][weights]. To use a local copy instead, save
`JiT-B_FD-SIM_bs1024_step62500.pth` as `outputs/checkpoint.pth` and append
`--checkpoint /workspace/outputs/checkpoint.pth` to both commands below.

~~~sh
tianyi/platforms/MUXI_C500/jit_b_fd_sim/run.sh --class-labels 0 10 --seed 42
~~~

## Evaluation

The [ImageNet evaluation](../../../../evaluation/imagenet100/README.md)
generates one image per class with seeds 42–141 and compares the 100 images
with the validation sample using CPU Clean-FID and KID.

~~~sh
python3 -m evaluation.imagenet100.evaluate_MUXIC500 --model jit_b_fd_sim
~~~

[weights]: https://huggingface.co/shy0423/JiT-B-FD-SIM-bs1024/tree/59b4b42937e17f0b05cf98350d32a0b7b9858118
