# Zoom Out Kontext LoRA

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. Each RGB input is center-cropped and resized to 512 × 512 with Lanczos. Sampling uses the FlowMatch Euler scheduler, 20 steps, guidance 3.5, a maximum area of 262,144 pixels, disabled automatic resizing and each fixture's CUDA seed. The model and Judge both receive the original fixture instruction. [LoRA revision](https://huggingface.co/reverentelusarca/flux-kontext-zoom-out-lora/tree/e1129d8098e60a7b8be3b4bfb7186fdafe8bc4d6) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/zoom_out_kontext_lora/run.sh \
  --image /workspace/tianyi/models/zoom_out_kontext_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model zoom_out_kontext_lora
```

Archived run `M001731-edit-12` generated and scored all 50 images. Its ImgEdit Judge mean was **3.33/5 (0.666)**. The 14 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
