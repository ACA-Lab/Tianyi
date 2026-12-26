# Qwen Image Edit Inpainting on MLU590

[Ostris's LoRA](https://huggingface.co/ostris/qwen_image_edit_inpainting/tree/b01f12fa47ee422a81be9850c6571b0daea11ee2)
fills areas marked in pure green (RGB 0, 255, 0). The [A100 benchmark](../../../models/qwen_green_screen_inpainting/infer.py)
marks the entire image for replacement. Both platforms use the input dimensions,
then resize the green canvas to 512 × 512. The prompt determines the new image.

## Inference

The launcher downloads [Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) and the LoRA from Hugging Face.

Example input · [castle.jpg](../../../models/qwen_green_screen_inpainting/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/qwen_green_screen_inpainting/run.sh \
  --image /workspace/tianyi/models/qwen_green_screen_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/cat.png
```

## ImgEdit

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_green_screen_inpainting
```

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits against the original inputs.
Each edit uses 16 steps, true CFG 4 and LoRA strength 1. CPU seeds run from 42 to 91.
