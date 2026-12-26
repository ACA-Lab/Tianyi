# Unsloth FLUX.1 Kontext Q4_K_M on MetaX C500

FLUX.1 Kontext edits a reference image from a text instruction. C500 uses the A100 ComfyUI workflow with the Q4_K_M denoiser, 28 Euler steps, the `simple` schedule, FLUX guidance 2.5 and CPU-seeded noise. [GGUF checkpoint](https://huggingface.co/unsloth/FLUX.1-Kontext-dev-GGUF/tree/3cd0dacb2f0b25df14be82287abc5e3c21a5928c) · [Text encoders](https://huggingface.co/comfyanonymous/flux_text_encoders/tree/6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. Accept the FLUX.1 Kontext terms and set `HF_TOKEN` to download the VAE on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [VAE and access terms](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev/tree/5b73edc910e96f4bf9588a4708e2b9a6d0755123)

Example input · [castle.jpg](../../../models/unsloth_kontext_gguf/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/unsloth_kontext_gguf/run.sh \
  --image /workspace/tianyi/models/unsloth_kontext_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Prepare the ImgEdit inputs and generate 50 images on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model unsloth_kontext_gguf --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model unsloth_kontext_gguf --phase generate
```

Share or copy `outputs/unsloth_kontext_gguf/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model unsloth_kontext_gguf --phase score --a100-judge
```

The accepted C500 run scored **0.698** on the same 50 samples as A100, which scored **0.692**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
