# FLUX.2 Klein 4B NVFP4

M000233 edits a single reference image with the publisher’s NVFP4 transformer and the ComfyUI FLUX.2 workflow. The original A100 run scaled the reference to one megapixel with nearest-exact interpolation and sampled with Euler, four Flux2Scheduler steps and CFG 1. [Transformer](https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-nvfp4/tree/1db2b2f776c24b76f1122e5f69ab1949fc620068) · [Text encoder and VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/tree/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux2_klein_4b_nvfp4_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_4b_nvfp4_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model flux2_klein_4b_nvfp4_edit
```

The archived ImgEdit-Bench run scored all 50 original images and instructions using seeds 42–91. Its judge mean was **3.80/5 = 0.760**, including 12 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
