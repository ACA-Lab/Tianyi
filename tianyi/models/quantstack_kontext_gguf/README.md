# QuantStack FLUX.1 Kontext Q4_K_M

This route loads the publisher’s Q4_K_M UNet with the ComfyUI-GGUF loader, CLIP-L, FP16 T5 and the FLUX VAE. Native Kontext image scaling and reference encoding condition a fresh 1024 × 1024 latent. The sampler uses Euler, the simple schedule, 28 steps, Flux guidance 2.5, CFG 1 and CPU-seeded noise. The graph receives the fixture’s original instruction. Use a Hugging Face account with access to the gated components. [Model](https://huggingface.co/QuantStack/FLUX.1-Kontext-dev-GGUF/tree/2d083027732f81e5548620b57ac47da22d30aa5a) · [Text encoders](https://huggingface.co/comfyanonymous/flux_text_encoders/tree/6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5) · [VAE](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev/tree/5b73edc910e96f4bf9588a4708e2b9a6d0755123)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/quantstack_kontext_gguf/run.sh \
  --image /workspace/tianyi/models/quantstack_kontext_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model quantstack_kontext_gguf
```

Run `M001629-edit-04` scored all 50 edits generated on one A100. The ImgEdit Judge mean was **3.53/5 (0.706)**. The 15 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
