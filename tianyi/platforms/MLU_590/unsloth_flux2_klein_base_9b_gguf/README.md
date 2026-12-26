# Unsloth FLUX.2 Klein Base 9B GGUF on MLU590

This workflow edits a reference image with the Q4_K_M FLUX.2 Klein Base 9B denoiser, the Qwen3 8B FP8 text encoder and the FLUX.2 VAE. ComfyUI scales the reference to one megapixel using nearest-exact interpolation. The resized reference sets the output dimensions. The sampler uses 50 Euler steps, CFG 4 and CPU-seeded noise. [GGUF checkpoint](https://huggingface.co/unsloth/FLUX.2-klein-base-9B-GGUF/tree/069a5df5ba8b7fe9f3355c8d4800486983ee8eb6) · [Text encoder](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B/tree/1138ce884c8e977cdacacbe779784fec4426bb3f) · [VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/tree/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965)

## Inference

Run from the repository root. The first run downloads the weights from Hugging Face. The command writes the edited image to `outputs/klein-edit.png`.

Example input · [castle.jpg](../../../models/unsloth_flux2_klein_base_9b_gguf/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/unsloth_flux2_klein_base_9b_gguf/run.sh \
  --image /workspace/tianyi/models/unsloth_flux2_klein_base_9b_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/klein-edit.png
```

## Evaluation

ImgEdit runs 50 fixed edits and scores each result with its source and instruction. The archived MLU590 run scored **3.95/5 (0.790)**. [Benchmark and Judge](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model unsloth_flux2_klein_base_9b_gguf
```

The run saves images, raw Judge responses and `metrics.json` under `outputs/unsloth_flux2_klein_base_9b_gguf/imgedit50-mlu590/`.
