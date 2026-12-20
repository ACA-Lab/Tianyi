# Joyfox Qwen Edit 2511 Upscale2K on MLU590

[Joyfox Upscale2K](https://huggingface.co/joyfox/Qwen-Image-Edit-2511-Upscale2K) is a LoRA for enhancing detail in photographs with [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511). The pipeline chooses the output dimensions from the input aspect ratio.

## Inference

Put a photo in `outputs/`. The launcher downloads both weights from Hugging Face and keeps the BF16 pipeline on one MLU590. The [A100 configuration](../../../models/joyfox_qwen_edit_2511_upscale_2k/config.json) sets 50 steps, true CFG 4 and the original adapter scale.

```bash
bash tianyi/platforms/MLU_590/joyfox_qwen_edit_2511_upscale_2k/run.sh \
  --image /outputs/photo.jpg --prompt "Enhance the fine details in the photo." \
  --seed 42 --output /outputs/enhanced.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model joyfox_qwen_edit_2511_upscale_2k
```

The runner downloads [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) and its judge. Each of the 50 instructions uses its own source image and a CPU seed from 42 to 91.
