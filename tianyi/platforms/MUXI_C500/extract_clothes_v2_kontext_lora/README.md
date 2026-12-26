# Extract Clothes V2 Kontext LoRA on MetaX C500

Extract Clothes V2 isolates clothing from a reference image for product-style edits. Both platforms use a 512 × 512 center crop, the BF16 FLUX.1 Kontext base, 20 denoising steps and guidance 3.5. The first run downloads the pinned [LoRA](https://huggingface.co/Tagbliton/kontext_extract_clothes_lora/tree/0b2dad5a4d473bac7f3769c0710f01f094b94558) and [FLUX.1 Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [mannequin.png](../../../models/extract_clothes_v2_kontext_lora/mannequin.png)

```sh
bash tianyi/platforms/MUXI_C500/extract_clothes_v2_kontext_lora/run.sh \
  --image /workspace/tianyi/models/extract_clothes_v2_kontext_lora/mannequin.png \
  --prompt 'Show the yellow shirt on a plain white background.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Prepare the ImgEdit inputs and generate 50 images on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model extract_clothes_v2_kontext_lora --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model extract_clothes_v2_kontext_lora --phase generate
```

Share or copy `outputs/extract_clothes_v2_kontext_lora/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model extract_clothes_v2_kontext_lora --phase score --a100-judge
```

The accepted C500 run scored **0.746** on the same 50 samples as A100, which scored **0.734**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
