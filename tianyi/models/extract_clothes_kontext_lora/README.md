# Product Photography Extract Clothes Kontext LoRA

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. Each RGB input is center-cropped and resized to 512 × 512 with Lanczos. Sampling uses the FlowMatch Euler scheduler, 28 steps, guidance 3.5, a maximum area of 262,144 pixels, disabled automatic resizing and each fixture's CUDA seed. The model receives the prefix `extract only the clothes over a plain background, product photography style` followed by the fixture instruction. The Judge receives the original instruction. [LoRA revision](https://huggingface.co/ovi054/extract-clothes-kontext-dev-lora/tree/79e33dad7810f2618ff8801c982ba48bfbefe56b) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [mannequin.png](mannequin.png)

```sh
bash tianyi/models/extract_clothes_kontext_lora/run.sh \
  --image /workspace/tianyi/models/extract_clothes_kontext_lora/mannequin.png \
  --prompt 'Show the yellow shirt on a plain white background.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model extract_clothes_kontext_lora
```

Archived run `M001508-edit-18` generated and scored all 50 images. Its ImgEdit Judge mean was **2.23/5 (0.446)**. The 8 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
