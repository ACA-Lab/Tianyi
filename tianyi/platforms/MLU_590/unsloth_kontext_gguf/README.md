# Unsloth FLUX.1 Kontext Q4_K_M on MLU590

This ComfyUI workflow edits a reference image with the Q4_K_M transformer, CLIP-L, FP16 T5 and the original FLUX VAE. It uses the same 1024 × 1024 latent, 28 Euler steps, simple schedule and CPU seed as the A100 benchmark. The launcher downloads the fixed files from Hugging Face. Set `HF_TOKEN` after accepting the gated VAE repository's license. [Unsloth release](https://huggingface.co/unsloth/FLUX.1-Kontext-dev-GGUF)

[Build the image](../../../../dockerfiles/README.md#mlu590-images)

Example input · [castle.jpg](../../../models/unsloth_kontext_gguf/castle.jpg)

```bash
tianyi/platforms/MLU_590/unsloth_kontext_gguf/run.sh \
  --image /workspace/tianyi/models/unsloth_kontext_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

The evaluation downloads the same 50 ImgEdit inputs used on A100 and scores the generated edits. [ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model unsloth_kontext_gguf
```
