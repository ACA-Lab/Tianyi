# InScene Kontext LoRA on MetaX C500

InScene generates a new view of the scene in a reference image. The shared BF16 pipeline crops the input to a 512 × 512 square, adds the InScene prompt prefix and runs 20 denoising steps with guidance 3.5. The first run downloads the pinned [InScene LoRA](https://huggingface.co/peteromallet/Flux-Kontext-InScene/tree/b49f4c12b2e5e28ab6c7283c1a4e1eced0e728a) and [FLUX.1 Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/inscene_kontext_lora/run.sh \
  --image /assets/input.jpg --prompt "the building from a closer vantage point" \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model inscene_kontext_lora
```

The accepted C500 run scored **0.686** on the same 50 samples as A100, which scored **0.690**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
