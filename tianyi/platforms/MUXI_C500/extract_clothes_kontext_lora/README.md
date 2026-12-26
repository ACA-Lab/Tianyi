# Extract Clothes Kontext LoRA on MetaX C500

This FLUX.1 Kontext LoRA isolates clothing from a photograph for
product-style images. Both platforms use a 512 × 512 Lanczos center crop,
BF16, CPU offload, 28 FlowMatch Euler steps and guidance 3.5. The launcher
downloads the [LoRA](https://huggingface.co/ovi054/extract-clothes-kontext-dev-lora/tree/79e33dad7810f2618ff8801c982ba48bfbefe56b)
and [FLUX.1 Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

Example input · [mannequin.png](../../../models/extract_clothes_kontext_lora/mannequin.png)

```bash
tianyi/platforms/MUXI_C500/extract_clothes_kontext_lora/run.sh \
  --image /workspace/tianyi/models/extract_clothes_kontext_lora/mannequin.png \
  --prompt 'Show the yellow shirt on a plain white background.' \
  --seed 42 --output /outputs/jacket.png
```

[ImgEdit](../../../../evaluation/imgedit/README.md) scores the same 50
source images and editing instructions as A100. C500 scored 2.14 out of 5
and A100 scored 2.23.

```bash
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model extract_clothes_kontext_lora
```
