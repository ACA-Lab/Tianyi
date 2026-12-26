# Wojak Kontext LoRA

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. Each RGB input is center-cropped and resized to 512 × 512 with Lanczos. Sampling uses the FlowMatch Euler scheduler, 20 steps, guidance 3.5, a maximum area of 262,144 pixels, disabled automatic resizing and each fixture's CUDA seed. The model receives the prefix `Convert to wojak style drawing` followed by the fixture instruction. The Judge receives the original instruction. [LoRA revision](https://huggingface.co/fal/Wojak-Kontext-Dev-LoRA/tree/d4c2df4d8af0f18650850361f8efe3c195a37f01) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/wojak_kontext_lora/run.sh \
  --image /workspace/tianyi/models/wojak_kontext_lora/portrait.jpg \
  --prompt 'Keep the expression and the pose.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model wojak_kontext_lora
```

Archived run `M000637-edit-21` generated and scored all 50 images. Its ImgEdit Judge mean was **2.95/5 (0.59)**. The 8 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
