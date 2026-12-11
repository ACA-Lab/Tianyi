# Kontext Big Head LoRA on MetaX C500

This FLUX.1 Kontext adapter enlarges a person's head in a reference
image. The shared workflow uses a BF16 model and VAE, FP16 text
encoding, and 28 Euler steps on a 1024 × 1024 latent. It adds the
author's prompt prefix automatically.

From the repository root, put the reference JPEG in the output
directory and run the shared C500 image with your allocated render
node. The launcher downloads the pinned adapter and base weights.
The Kontext download requires a Hugging Face account with access.
[Adapter](https://huggingface.co/ostris/kontext_big_head_lora/tree/39720e84e81fa8818630714870c817ffe5f40512) · [Kontext weights](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev/tree/5b73edc910e96f4bf9588a4708e2b9a6d0755123)

```sh
tianyi/platforms/MUXI_C500/kontext_big_head_lora/run.sh \
  --image /outputs/portrait.jpg --prompt 'Keep the background as it is.' \
  --seed 42 --output /outputs/big-head.png
```

Run the 50-image ImgEdit benchmark with its fixed reference images,
instructions, and seeds. The Judge receives the original instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model kontext_big_head_lora
```

[ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
