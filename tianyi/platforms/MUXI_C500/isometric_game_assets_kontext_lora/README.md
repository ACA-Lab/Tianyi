# Isometric Game Assets Kontext LoRA on MetaX C500

Isometric Game Assets turns a reference into a 2D illustration of an isometric game asset. Both platforms use a 512 × 512 center crop, the BF16 FLUX.1 Kontext base, 20 denoising steps and guidance 3.5. The first run downloads the pinned [LoRA](https://huggingface.co/fal/3D-Game-Assets-Kontext-Dev-LoRA/tree/9051b7576e64adbb0c7ec8c53321de580bdda2de) and [FLUX.1 Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/isometric_game_assets_kontext_lora/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/isometric_game_assets_kontext_lora/run.sh \
  --image /workspace/tianyi/models/isometric_game_assets_kontext_lora/castle.jpg \
  --prompt 'An isometric model of the castle.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model isometric_game_assets_kontext_lora
```

The accepted C500 run scored **0.502** on the same 50 samples as A100, which scored **0.486**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
