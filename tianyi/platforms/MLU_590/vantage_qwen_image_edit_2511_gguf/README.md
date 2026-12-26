# Vantage Qwen-Image-Edit-2511 Q4_K_M on MLU590

[Vantage Qwen-Image-Edit-2511 Q4_K_M](https://huggingface.co/vantagewithai/Qwen-Image-Edit-2511-GGUF/tree/e46674c6c19a2de7a7f7e0a42227c5bb70f114cd)
edits a source image from a text instruction. The MLU launcher uses the
[A100 workflow](../../../models/vantage_qwen_image_edit_2511_gguf/workflow.json).
It resizes the input to one megapixel with Lanczos interpolation, preserving
the aspect ratio. Both platforms use 40 Euler steps, the simple schedule,
CFG 4, AuraFlow shift 3 and CFGNorm strength 1.

## Inference

The launcher downloads the GGUF weights, text encoder and VAE from the [pinned Hugging Face repositories](../../../models/vantage_qwen_image_edit_2511_gguf/config.json).

Example input · [castle.jpg](../../../models/vantage_qwen_image_edit_2511_gguf/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/vantage_qwen_image_edit_2511_gguf/run.sh \
  --image /workspace/tianyi/models/vantage_qwen_image_edit_2511_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

## ImgEdit

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model vantage_qwen_image_edit_2511_gguf
```

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the same 50 image and instruction
pairs as the A100 run. It generates one edit per pair with CPU seeds 42–91
and reports the mean ImgEdit Judge score.
