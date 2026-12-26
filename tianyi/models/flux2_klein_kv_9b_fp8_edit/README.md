# FLUX.2 Klein 9B KV FP8

M000237 runs the native ComfyUI KV-cached editing workflow on one A100. It scales the reference to one megapixel with Lanczos, encodes it for both conditioning branches and generates with four Euler steps and CFG 1. [FP8 transformer](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-kv-fp8/tree/8430c03ee457ea86907ed31a009cd56280df003d) · [Text encoder](https://huggingface.co/Comfy-Org/flux2-klein-9b/tree/1138ce884c8e977cdacacbe779784fec4426bb3f) · [VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/tree/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux2_klein_kv_9b_fp8_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_kv_9b_fp8_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model flux2_klein_kv_9b_fp8_edit
```

The archived ImgEdit-Bench run scored all 50 source images and instructions using seeds 42–91. Its judge mean was **3.74/5 = 0.748**, including 13 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
