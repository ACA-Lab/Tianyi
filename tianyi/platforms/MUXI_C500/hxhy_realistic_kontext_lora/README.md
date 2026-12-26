# HXHY Realistic Kontext LoRA on MetaX C500

HXHY uses an image reference for photorealistic edits. The runner selects the left third of the reference before cropping it. Both platforms use a 512 × 512 center crop, the BF16 FLUX.1 Kontext base, 20 denoising steps and guidance 3.5. The first run downloads the pinned [LoRA](https://huggingface.co/xiaolxl/HXHY-Asian-style-realism-Realistic-KontextLoRA/tree/1d56c3a1ab87ee09de8a9860c85c58f5eb3559e4) and [FLUX.1 Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [sailboat-panels.png](../../../models/hxhy_realistic_kontext_lora/sailboat-panels.png)

```sh
bash tianyi/platforms/MUXI_C500/hxhy_realistic_kontext_lora/run.sh \
  --image /workspace/tianyi/models/hxhy_realistic_kontext_lora/sailboat-panels.png \
  --prompt 'A photograph of a small sailboat on a mountain lake.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Prepare the ImgEdit inputs and generate 50 images on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model hxhy_realistic_kontext_lora --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model hxhy_realistic_kontext_lora --phase generate
```

Share or copy `outputs/hxhy_realistic_kontext_lora/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model hxhy_realistic_kontext_lora --phase score --a100-judge
```

The accepted C500 run scored **0.588** on the same 50 samples as A100, which scored **0.574**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
