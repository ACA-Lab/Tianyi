# Unsloth FLUX.2 Klein 9B GGUF on MLU590

This FLUX.2 Klein checkpoint edits reference images with the Q4_K_M
weights from Unsloth. The workflow uses the FP8-mixed Qwen encoder and
the FLUX.2 VAE. It scales the input to one megapixel with nearest-exact
interpolation and uses four Euler steps, CFG 1 and CPU-seeded noise.
The checkpoints download from pinned Hugging Face revisions.
[Unsloth checkpoint](https://huggingface.co/unsloth/FLUX.2-klein-9B-GGUF/tree/fde8634245fe6b749a221c25b34672b5b8fbd079)

Run from the repository root with the shared MLU590 image.

Example input · [castle.jpg](../../../models/unsloth_flux2_klein_9b_gguf/castle.jpg)

```bash
tianyi/platforms/MLU_590/unsloth_flux2_klein_9b_gguf/run.sh \
  --image /workspace/tianyi/models/unsloth_flux2_klein_9b_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

ImgEdit runs the same reference images, instructions and 50-case
scoring protocol as A100. [ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model unsloth_flux2_klein_9b_gguf
```
