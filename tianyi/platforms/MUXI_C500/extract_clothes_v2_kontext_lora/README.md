# Extract Clothes V2 Kontext LoRA on MetaX C500

Extract Clothes V2 isolates clothing from a reference image for product-style edits. Both platforms use a 512 × 512 center crop, the BF16 FLUX.1 Kontext base, 20 denoising steps and guidance 3.5. The first run downloads the pinned [LoRA](https://huggingface.co/Tagbliton/kontext_extract_clothes_lora/tree/0b2dad5a4d473bac7f3769c0710f01f094b94558) and [FLUX.1 Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/extract_clothes_v2_kontext_lora/run.sh \
  --image /assets/input.jpg --prompt "Extract only the coat on a white background" \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model extract_clothes_v2_kontext_lora
```

The accepted C500 run scored **0.746** on the same 50 samples as A100, which scored **0.734**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
