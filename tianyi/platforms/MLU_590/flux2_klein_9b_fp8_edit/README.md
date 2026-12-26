# FLUX.2 Klein 9B FP8 on MLU590

[FLUX.2 Klein 9B FP8](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8) edits a reference image from a text instruction. The launcher downloads the FP8 transformer, Qwen3-8B encoder and FLUX.2 VAE at the revisions pinned in the [A100 configuration](../../../models/flux2_klein_9b_fp8_edit/config.json). Sign in to Hugging Face with access to the gated files.

## Edit an image

The shared ComfyUI graph resizes it to one megapixel and uses the resulting dimensions for four Euler steps at CFG 1. Sampling runs in BF16 on MLU590. The CPU computes the Qwen rotary frequency powers and the FP64 phase for FLUX.2.

Example input · [castle.jpg](../../../models/flux2_klein_9b_fp8_edit/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/flux2_klein_9b_fp8_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_9b_fp8_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_klein_9b_fp8_edit
```

The evaluator runs the 50 benchmark instructions with seeds 42–91 and scores each edit with ImgEdit Judge. It divides the mean score by five.
