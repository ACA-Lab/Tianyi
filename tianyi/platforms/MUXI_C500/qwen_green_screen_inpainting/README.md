# Qwen Green-Screen Inpainting on MetaX C500

[Ostris Inpainting](https://huggingface.co/ostris/qwen_image_edit_inpainting) marks editable pixels in green. The ImgEdit protocol masks the entire frame. The pipeline receives a solid green 512 × 512 image and the editing instruction, so this run measures full-frame generation.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node and save a source image as `outputs/photo.jpg`. The first run downloads [Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/qwen_green_screen_inpainting/run.sh \
  --image /outputs/photo.jpg --prompt "Paint a seaside village in watercolor." \
  --seed 42 --output /outputs/qwen_green_screen_inpainting.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 images against the original sources and instructions. Both platforms use BF16, 16 steps, guidance 4, true CFG 4 and CPU seeds 42–91.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_green_screen_inpainting
```
