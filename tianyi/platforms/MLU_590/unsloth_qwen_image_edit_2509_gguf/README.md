# Unsloth Qwen-Image-Edit-2509 Q4_K_M on MLU590

[Qwen-Image-Edit-2509 Q4_K_M](https://huggingface.co/unsloth/Qwen-Image-Edit-2509-GGUF/tree/48752c5393a687d8db127a0a31367c54b8104296) edits an image from a text instruction. The launcher downloads the pinned GGUF checkpoint, text encoder and VAE. It scales the input to one megapixel with Lanczos interpolation and uses 40 Euler steps, the simple schedule, CFG 4 and shift 3.

## Inference

Example input · [castle.jpg](../../../models/unsloth_qwen_image_edit_2509_gguf/castle.jpg)

```bash
tianyi/platforms/MLU_590/unsloth_qwen_image_edit_2509_gguf/run.sh \
  --image /workspace/tianyi/models/unsloth_qwen_image_edit_2509_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model unsloth_qwen_image_edit_2509_gguf
```

On the same 50 ImgEdit cases, A100 scored 0.780 and the aligned MLU590 run scored 0.790.
