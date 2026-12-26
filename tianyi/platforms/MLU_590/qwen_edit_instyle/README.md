# Qwen Image Edit InStyle on MLU590

[InStyle 0.5](https://huggingface.co/peteromallet/Qwen-Image-Edit-InStyle) uses a reference image to set the style of a new scene. The launcher downloads the LoRA and [Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) from Hugging Face. Layers move from host memory to one MLU590 for BF16 inference.

## Inference

Describe the scene directly. The [shared editor](../../../models/qwen_edit_instyle/infer.py) adds `Make an image in this style of ` and samples for 50 steps with true CFG 4.

Example input · [flux-clay.jpg](../../../models/qwen_edit_instyle/flux-clay.jpg)

```sh
bash tianyi/platforms/MLU_590/qwen_edit_instyle/run.sh \
  --image /workspace/tianyi/models/qwen_edit_instyle/flux-clay.jpg \
  --prompt 'A small fishing boat at sunrise.' \
  --seed 42 --output /outputs/boat.png
```

The editor takes the crop from (875, 400) to (2015, 1570) and resizes it to 512 × 512. Use a large enough reference to avoid black padding outside the image.

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_instyle
```

The [ImgEdit runner](../../../../evaluation/imgedit/README.md) prepares 50 images with seeds 42–91. The judge sees each original image, its unmodified instruction and the generated result. The normalized mean was **0.610** on MLU590 and **0.620** on A100.
