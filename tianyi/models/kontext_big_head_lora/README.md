# Kontext Big Head LoRA

The graph loads the BF16 Kontext checkpoint with the default UNet loader, CLIP-L, FP16 T5 and the FLUX VAE. It scales the RGB source with the native Kontext node, encodes the reference, and samples from an empty 1024 × 1024 latent. Euler takes 28 simple-schedule steps with CFG 1, Flux guidance 2.5, denoise 1 and CPU-seeded noise. The model sees `give this person a big head ` before the original instruction. The Judge receives the original instruction. Use a Hugging Face account with access to Kontext. [Adapter](https://huggingface.co/ostris/kontext_big_head_lora/tree/39720e84e81fa8818630714870c817ffe5f40512) · [Kontext weights](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev/tree/5b73edc910e96f4bf9588a4708e2b9a6d0755123) · [Text encoders](https://huggingface.co/comfyanonymous/flux_text_encoders/tree/6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5)

Example input · [portrait.jpg](portrait.jpg)

```sh
GPU_ID=0,1 bash tianyi/models/kontext_big_head_lora/run.sh \
  --image /workspace/tianyi/models/kontext_big_head_lora/portrait.jpg \
  --prompt 'Keep the expression and the pose.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model kontext_big_head_lora
```

Run `M001485-edit-03` scored 50 edits. The sampler reported two visible A100s. The launcher exposes two GPUs by default and the graph uses the default Comfy device. The ImgEdit Judge mean was **2.84/5 (0.568)**. Thirteen responses violated the rubric’s ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
