# Bullerwins FLUX.1 Kontext Q4_K_M on MetaX C500

This [quantized Kontext model](https://huggingface.co/bullerwins/FLUX.1-Kontext-dev-GGUF/tree/39bb4a6ae39de7f5d4e4287df0a3ebce7586227d) edits an RGB image from an instruction.
The workflow uses [CLIP-L and FP16 T5](https://huggingface.co/comfyanonymous/flux_text_encoders/tree/6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5) for the text and the
[FLUX VAE](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev/tree/5b73edc910e96f4bf9588a4708e2b9a6d0755123) for the scaled reference image.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your assigned render node. For gated downloads, export `HF_TOKEN` with access to the Kontext VAE.

Example input · [castle.jpg](../../../models/bullerwins_kontext_gguf/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/bullerwins_kontext_gguf/run.sh \
  --image /workspace/tianyi/models/bullerwins_kontext_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

The sampler uses 28 Euler steps, the simple schedule, Flux guidance 2.5,
CFG 1 and CPU noise. It generates a 1024 × 1024 image.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 edits with seeds
42–91. The normalized score was **0.706** on C500 and **0.678** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model bullerwins_kontext_gguf
```
