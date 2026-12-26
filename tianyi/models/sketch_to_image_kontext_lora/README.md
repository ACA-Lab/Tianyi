# Sketch to Image Kontext LoRA

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. Each RGB input is center-cropped and resized to 512 × 512 with Lanczos. Sampling uses the FlowMatch Euler scheduler, 28 steps, guidance 3.5, a maximum area of 262,144 pixels, disabled automatic resizing and each fixture's CUDA seed. The model receives the prefix `Convert this sketch into real life version,  follow exact structure` followed by the fixture instruction. The Judge receives the original instruction. [LoRA revision](https://huggingface.co/gokaygokay/Sketch-to-Image-Kontext-Dev-LoRA/tree/f26f0c59db539ee777915fae117799df53f43642) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [drawing.png](drawing.png)

```sh
bash tianyi/models/sketch_to_image_kontext_lora/run.sh \
  --image /workspace/tianyi/models/sketch_to_image_kontext_lora/drawing.png \
  --prompt 'A wooden bench in a park in autumn.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model sketch_to_image_kontext_lora
```

The released checkpoint contains a rank-16 output projection. The archived loader supplied two all-zero LoRA tensors for the missing final adaptive normalization branch required by the pinned Diffusers converter.

Archived run `M000729-edit-04` generated and scored all 50 images. Its ImgEdit Judge mean was **2.98/5 (0.596)**. The 15 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
