# QuantStack FLUX.1 Kontext Q4_K_M on MLU590

QuantStack’s Q4_K_M version of FLUX.1 Kontext edits a reference image from a text instruction. The shared ComfyUI workflow uses a 1024 × 1024 latent, Euler with the simple schedule, 28 steps and guidance 2.5. The runner downloads the pinned GGUF, text encoders and VAE. The VAE repository requires an accepted Hugging Face license and `HF_TOKEN`. [Checkpoint](https://huggingface.co/QuantStack/FLUX.1-Kontext-dev-GGUF/tree/2d083027732f81e5548620b57ac47da22d30aa5a)

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

Example input · [castle.jpg](../../../models/quantstack_kontext_gguf/castle.jpg)

```bash
tianyi/platforms/MLU_590/quantstack_kontext_gguf/run.sh \
  --image /workspace/tianyi/models/quantstack_kontext_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

ImgEdit downloads the 50 benchmark images, runs the model and scores the edits
against the original instructions. [ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model quantstack_kontext_gguf
```
