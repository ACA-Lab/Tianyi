# FLUX.2 Klein 9B FP8

The 9B distilled FP8 UNet uses the mixed-FP8 Qwen 3 8B text encoder and the small FLUX.2 decoder. The source is scaled to one megapixel using nearest-exact interpolation. The output latent and four-step Flux2 scheduler take their width and height from that source. ComfyUI samples with Euler, CFG 1 and CPU-seeded noise. The graph receives the fixture’s original instruction. Use a Hugging Face account with access to the gated components. [Model](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8/tree/902d9d510b51533e07729f19211414a3648b77d2) · [Text encoder](https://huggingface.co/Comfy-Org/flux2-klein-9b/tree/1138ce884c8e977cdacacbe779784fec4426bb3f) · [VAE](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/tree/a3efc24f613ef42d9428af62fdbd6f5fd8856c4a)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux2_klein_9b_fp8_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_9b_fp8_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model flux2_klein_9b_fp8_edit
```

Run `M000235-edit-08` scored all 50 edits generated on one A100. The ImgEdit Judge mean was **3.95/5 (0.790)**. The 14 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
