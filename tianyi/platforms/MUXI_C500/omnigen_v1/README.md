# OmniGen v1 on MetaX C500

[OmniGen v1](https://github.com/VectorSpaceLab/OmniGen/tree/d4752019ae16741dc3801fd4989432aad4c81a4f)
edits a photograph from a written instruction. The A100 and C500 runners use the same
image reference token and download the
[checkpoint and VAE](https://huggingface.co/Shitao/OmniGen-v1/tree/58e249c7c7634423c0ba41c34a774af79aa87889)
on first use.

## Edit one image

From the repository root and set `MUXI_RENDER_DEVICE` to the allocated card's render node.

Example input · [castle.jpg](../../../models/omnigen_v1/castle.jpg)

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/omnigen_v1/run.sh \
  --image /workspace/tianyi/models/omnigen_v1/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/watercolor.png
```

The editor saves `outputs/watercolor.png` at 1024 × 1024. It runs the
transformer in BF16 and the VAE in FP32 for 50 steps with text guidance
2.5 and image guidance 1.6. The seed controls the initial noise. The VAE
samples the source image latent separately.

## Evaluate on ImgEdit

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model omnigen_v1
```

The [evaluator](../../../../evaluation/imgedit/README.md) downloads the
[ImgEdit dataset and Judge weights](https://huggingface.co/sysuyy/ImgEdit).
It runs 50 edits with seeds 42–91 and scores each edit against the original
instruction. The C500 run averaged 3.14/5 (0.628) with the same image
processor as the A100 run (3.27/5, or 0.654).
