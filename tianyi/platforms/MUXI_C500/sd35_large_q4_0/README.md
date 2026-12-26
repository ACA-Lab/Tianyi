# Stable Diffusion 3.5 Large Q4_0 on MetaX C500

Stable Diffusion 3.5 Large Q4_0 generates 1024 × 1024 images from text. The [A100 workflow](../../../models/sd35_large_q4_0/workflow.json) runs the quantized denoiser and VAE on the first card and CLIP-L, CLIP-G and T5-XXL on the second. It uses 28 Euler steps, the simple schedule, CFG 4.5 and shift 3.

Use the shared C500 image and set `MUXI_RENDER_DEVICES` to your two allocated render nodes. Accept the [SD3.5 Large license](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) and set `HF_TOKEN` for access to CLIP-G and the VAE. The launcher downloads these weights, the [city96 checkpoint](https://huggingface.co/city96/stable-diffusion-3.5-large-gguf) and the [remaining text encoders](https://huggingface.co/comfyanonymous/flux_text_encoders) on first use.

```sh
bash tianyi/platforms/MUXI_C500/sd35_large_q4_0/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/sd35_large_q4_0/bench.png
```

[GenEval](../../../../evaluation/geneval/README.md) uses the same 100 prompts and seeds 42–141 as A100. Both platforms scored **0.975**, with 80/80 single-object and 19/20 two-object images correct.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_large_q4_0
```
