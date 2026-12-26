# JoyAI Image Edit Plus on MLU590

JoyAI Image Edit Plus edits one reference image from a text instruction. The ComfyUI workflow uses the JoyAI Plus denoiser, Qwen3-VL-8B encoder and Wan 2.1 VAE. It generates a 1024 × 1024 image with 30 Euler steps, the normal schedule and CFG 4. [Model weights](https://huggingface.co/jdopensource/JoyAI-Image-Edit-Plus-ComfyUI/tree/d99f015974e9e5c720288e0c3c48343e71ebc036)

## Inference

The shared MLU590 image downloads the three pinned model files on first use.

Example input · [castle.jpg](../../../models/joyai_image_edit_plus_comfyui/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/joyai_image_edit_plus_comfyui/run.sh \
  --image /workspace/tianyi/models/joyai_image_edit_plus_comfyui/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --output /outputs/joyai_edit.png
```

## Evaluation

ImgEdit runs the fixed set of 50 images and instructions. The archived MLU590 run scored 0.762.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model joyai_image_edit_plus_comfyui
```
