# Stable Diffusion 3.5 Small Preview 1 on MetaX C500

[SD3.5 Small Preview 1](https://huggingface.co/kpsss34/Stable-Diffusion-3.5-Small-Preview1)
generates images from text with three text encoders. The shared C500 image
includes the [author's pipeline](https://github.com/kpsss34/ComfyUI-kpsss34/blob/3ad8381df077dfe24faaac8505a53a26dc34ee65/pipeline_stable_diffusion_3_S.py).
It uses BF16 and the FlowMatch Euler scheduler with shift 3.

## Generate an image

Accept the checkpoint terms on Hugging Face, set `HF_TOKEN` and
`MUXI_RENDER_DEVICE`, and run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/sd35_small_preview1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) generates one image per
prompt with CPU seeds 42 through 141. Both devices use the author's
768 × 768 resolution, 40 steps, guidance 5 and an empty negative prompt.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_small_preview1
```
