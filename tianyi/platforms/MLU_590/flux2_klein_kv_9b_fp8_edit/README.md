# FLUX.2 Klein 9B KV FP8 on MLU590

[FLUX.2 Klein 9B KV FP8](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-kv-fp8) caches the reference image's keys and values across denoising steps. The [ComfyUI workflow](../../../models/flux2_klein_kv_9b_fp8_edit/workflow.json) uses four Euler steps, guidance 1 and a canvas sized to the input aspect ratio.

## Inference

The launcher downloads the FP8 model, Qwen3 text encoder and FLUX.2 VAE from Hugging Face. Sign in with access to the model before the first run.

Example input · [castle.jpg](../../../models/flux2_klein_kv_9b_fp8_edit/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/flux2_klein_kv_9b_fp8_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_kv_9b_fp8_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/sketch.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_klein_kv_9b_fp8_edit
```

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits with seeds 42–91. The normalized Judge mean was **0.736** on MLU590 and **0.748** on A100.
