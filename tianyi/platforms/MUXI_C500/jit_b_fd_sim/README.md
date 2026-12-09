# JiT-B FD-SIM on MetaX C500

JiT-B FD-SIM generates a 256 × 256 image from an ImageNet class label in one Euler step. The C500 launcher uses BF16 autocast and the same checkpoint and seed sequence as A100. Set `MUXI_RENDER_DEVICE` when using the [shared C500 image][image].

The [checkpoint][weights] requires Hugging Face access. Set `HF_TOKEN` with access to the repository, or place the same checkpoint under `outputs` and pass `--checkpoint /outputs/checkpoint.pth`.

~~~sh
tianyi/platforms/MUXI_C500/jit_b_fd_sim/run.sh --class-labels 0 10 --seed 42
python3 -m evaluation.imagenet100.evaluate_MUXIC500 --model jit_b_fd_sim
~~~

The [ImageNet evaluation][evaluation] pairs 100 generated images with public validation images and reports CPU Clean-FID and KID.

[weights]: https://huggingface.co/shy0423/JiT-B-FD-SIM-bs1024/tree/59b4b42937e17f0b05cf98350d32a0b7b9858118
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/imagenet100/README.md
