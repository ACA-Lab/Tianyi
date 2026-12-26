# Virtual Try-On Kontext LoRA on MetaX C500

This [virtual try-on adapter](https://huggingface.co/ovi054/virtual-tryon-kontext-lora)
edits clothing in a single photo. The [A100 loader](../../../models/virtual_tryon_kontext_lora/infer.py)
fuses the adapter at weight 1 into the BF16 [FLUX.1 Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
after moving the pipeline to the card.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the base weights and adapter.

Example input · [outfit-board.png](../../../models/virtual_tryon_kontext_lora/outfit-board.png)

```sh
bash tianyi/platforms/MUXI_C500/virtual_tryon_kontext_lora/run.sh \
  --image /workspace/tianyi/models/virtual_tryon_kontext_lora/outfit-board.png \
  --prompt 'Put the reference outfit on the person.' \
  --seed 42 --output /outputs/result.png
```

The model takes the original RGB image and its dimensions. It adds `wear it `
before the instruction and uses 28 steps with guidance 2.5.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 single-turn edits
with CPU seeds 42–91. The Judge receives the original instruction,
source image and generated result. C500 scored 3.55/5 and A100 scored 3.43/5.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model virtual_tryon_kontext_lora
```
