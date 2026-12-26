# Overlay Kontext LoRA

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. Each RGB input is center-cropped and resized to 512 × 512 with Lanczos. Sampling uses the FlowMatch Euler scheduler, 20 steps, guidance 3.5, a maximum area of 262,144 pixels, disabled automatic resizing and each fixture's CUDA seed. The model receives the prefix `place it` followed by the fixture instruction. The Judge receives the original instruction. [LoRA revision](https://huggingface.co/ilkerzgi/Overlay-Kontext-Dev-LoRA/tree/5007cf5829cea5cad8ab4922633e320c1c2f0500) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/overlay_kontext_lora/run.sh \
  --image /workspace/tianyi/models/overlay_kontext_lora/mug.png \
  --prompt 'Place the mug on a wooden table near a window.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model overlay_kontext_lora
```

Archived run `M000892-edit-06` generated and scored all 50 images. Its ImgEdit Judge mean was **3.22/5 (0.644)**. The 17 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
