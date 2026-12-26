# Fluffy Kontext LoRA on MetaX C500

Fluffy Kontext gives objects in a reference image a soft, furry texture. It uses the same one-megapixel ComfyUI graph as A100, with the FP8 loader, 25 Euler steps, a simple schedule, CFG 1 and CPU-seeded noise. The first run fetches the pinned [FLUX.1 Kontext weights](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev/tree/5b73edc910e96f4bf9588a4708e2b9a6d0755123), [text encoders](https://huggingface.co/comfyanonymous/flux_text_encoders/tree/6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5) and [Fluffy LoRA](https://huggingface.co/drbaph/Fluffy-kontext-LoRA/tree/27ba3becc685afbd1b48b9ad65fdc51d3758ee98). Set `HF_TOKEN` to a token with access to the base weights.

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [avatar.png](../../../models/fluffy_kontext_lora/avatar.png)

```sh
bash tianyi/platforms/MUXI_C500/fluffy_kontext_lora/run.sh \
  --image /workspace/tianyi/models/fluffy_kontext_lora/avatar.png \
  --prompt 'Turn the character into a plush toy.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model fluffy_kontext_lora
```

The C500 Judge uses SDPA with the original attention windows packed into one mask in the first vision block. On the 50-image set, C500 scored **0.664** and A100 scored **0.650**. Scoring the A100 images with the C500 Judge yielded **0.658**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
