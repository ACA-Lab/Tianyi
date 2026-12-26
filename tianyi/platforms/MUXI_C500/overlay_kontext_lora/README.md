# Overlay Kontext LoRA on MetaX C500

Overlay places a composited subject naturally into a scene. Both platforms add `place it` before the edit instruction and use a 512 × 512 center crop, BF16, 20 steps and guidance 3.5. The first run downloads the pinned [Overlay LoRA](https://huggingface.co/ilkerzgi/Overlay-Kontext-Dev-LoRA/tree/5007cf5829cea5cad8ab4922633e320c1c2f0500) and [FLUX.1 Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/overlay_kontext_lora/run.sh \
  --image /assets/composite.jpg --prompt "Blend the foreground subject with the scene lighting" \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model overlay_kontext_lora
```

With the same prompt prefix on both platforms, C500 scored **0.662** and A100 scored **0.644** on the 50-image set. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
