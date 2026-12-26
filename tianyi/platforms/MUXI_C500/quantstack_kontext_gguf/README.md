# QuantStack FLUX.1 Kontext Q4_K_M on MetaX C500

FLUX.1 Kontext edits a reference image from a text instruction. This Q4_K_M checkpoint uses the shared A100 workflow with 28 Euler steps, Flux guidance 2.5 and a 1024 × 1024 output. [QuantStack weights](https://huggingface.co/QuantStack/FLUX.1-Kontext-dev-GGUF/tree/2d083027732f81e5548620b57ac47da22d30aa5a)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE`, and set `HF_TOKEN` for a Hugging Face account with access to the [FLUX VAE](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev).

Example input · [castle.jpg](../../../models/quantstack_kontext_gguf/castle.jpg)

```sh
tianyi/platforms/MUXI_C500/quantstack_kontext_gguf/run.sh \
  --image /workspace/tianyi/models/quantstack_kontext_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

The [ImgEdit evaluation](../../../../evaluation/imgedit/README.md) uses the same 50 requests and rubric as A100. The C500 Judge uses BF16 with SDPA.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model quantstack_kontext_gguf
```
