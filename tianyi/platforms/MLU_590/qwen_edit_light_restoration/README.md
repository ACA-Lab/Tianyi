# Qwen Image Edit 2509 Light Restoration on MLU590

The [Light Restoration V2 LoRA](https://huggingface.co/dx8152/Qwen-Image-Edit-2509-Light_restoration/tree/ec37e0648c491f533456f801ac9aac936af3c3aa)
softens harsh shadows and highlights using Qwen Image Edit 2509. The runner
downloads the pinned base and adapter from Hugging Face. It fits the input
within 512 × 512 and increases contrast before running the BF16 pipeline
with 20 steps and true CFG 4.

Put the input image in the directory mounted as `/outputs`.

```sh
bash tianyi/platforms/MLU_590/qwen_edit_light_restoration/run.sh \
  --image /outputs/input.jpg --prompt "Soften the shadows and light the scene evenly" \
  --seed 42 --output /outputs/relit.png
```

ImgEdit downloads 50 source images and instructions and scores the resulting edits.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_light_restoration
```
