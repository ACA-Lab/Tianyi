# Fluffy Kontext LoRA

The graph loads the BF16 Kontext checkpoint with the fast FP8 UNet loader, CLIP-L, FP8 T5 and the FLUX VAE. The source is bicubically scaled to one megapixel, encoded as a reference and reused as the sampler input latent. Flux guidance is 2.5. Euler takes 25 simple-schedule steps with CFG 1, denoise 1 and CPU-seeded noise. The model sees `make this object fluffy ` before the original instruction. The Judge receives the original instruction. Use a Hugging Face account with access to Kontext. [Adapter](https://huggingface.co/drbaph/Fluffy-kontext-LoRA/tree/27ba3becc685afbd1b48b9ad65fdc51d3758ee98) · [Kontext weights](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev/tree/5b73edc910e96f4bf9588a4708e2b9a6d0755123) · [Text encoders](https://huggingface.co/comfyanonymous/flux_text_encoders/tree/6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5)

Example input · [avatar.png](avatar.png)

```sh
bash tianyi/models/fluffy_kontext_lora/run.sh \
  --image /workspace/tianyi/models/fluffy_kontext_lora/avatar.png \
  --prompt 'Turn the character into a plush toy.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model fluffy_kontext_lora
```

Run `M000520-edit-32` scored 50 edits. One A100 was visible to the sampler. The ImgEdit Judge mean was **3.25/5 (0.650)**. Twenty-one responses violated the rubric’s ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
