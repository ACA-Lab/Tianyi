# LTX 2.3 10Eros LoRA on MetaX C500

The 10Eros delta adapter animates an image with LTX 2.3 Distilled 1.1.
The shared workflow applies the adapter at strength 1 and uses eight BF16
Euler ancestral CFG++ steps with guidance 1. It writes 121 frames at
512 × 768 and 24 fps with generated audio.
[10Eros adapter](https://huggingface.co/adrepale/LTX2.3-10Eros-LoRA/tree/848ca4a86cd8f8930b39f1a123d6d62f116c816a)
· [LTX base weights](https://huggingface.co/Lightricks/LTX-2.3/tree/c1521179de480464f366a98a9d9b2acc4cc097b9)

Build the shared image from the repository root and put the condition image
in the host `outputs` directory. The launcher downloads the pinned weights
on first use.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/ltx_10eros/run.sh \
  --image /outputs/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/10eros.mp4
```

The evaluator uses the same 15 condition images, prompts and seeds as A100.
It evaluates the video on CPU with ten VBench I2V dimensions.
[VBench I2V fixtures and setup](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx_10eros
```
