# Unsloth FLUX.2 Klein Base 9B GGUF on MetaX C500

The [Q4_K_M checkpoint](https://huggingface.co/unsloth/FLUX.2-klein-base-9B-GGUF/tree/069a5df5ba8b7fe9f3355c8d4800486983ee8eb6) edits one image from a text instruction.
The ComfyUI workflow scales the RGB input to one megapixel and uses the
[FLUX.2 VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/tree/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965) and [Qwen 3 text encoder](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B/tree/1138ce884c8e977cdacacbe779784fec4426bb3f).

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your assigned render node. The first run downloads all three files from Hugging Face.

Example input · [castle.jpg](../../../models/unsloth_flux2_klein_base_9b_gguf/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/unsloth_flux2_klein_base_9b_gguf/run.sh \
  --image /workspace/tianyi/models/unsloth_flux2_klein_base_9b_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

The BF16 sampler uses 50 Euler steps, the FLUX.2 schedule, CFG 4
and CPU-generated noise.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 edits with seeds
42–91. The normalized score was **0.806** on C500 and **0.798** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model unsloth_flux2_klein_base_9b_gguf
```
