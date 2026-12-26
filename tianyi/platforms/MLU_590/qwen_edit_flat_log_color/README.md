# Qwen Edit 2509 Flat Log Color on MLU590

The Flat Log Color LoRA lowers contrast and saturation to leave room for color grading. The launcher downloads the pinned Qwen Image Edit 2509 base and LoRA from Hugging Face. It resizes the RGB input to 512 × 512 and adds the author's `flatcolor` instruction before running the 12-step edit at true CFG 4. [Model card](https://huggingface.co/tlennon-ie/QwenEdit2509-FlatLogColor)

Example input · [castle.jpg](../../../models/qwen_edit_flat_log_color/castle.jpg)

```bash
tianyi/platforms/MLU_590/qwen_edit_flat_log_color/run.sh \
  --image /workspace/tianyi/models/qwen_edit_flat_log_color/castle.jpg \
  --prompt 'Enhance the colors and preserve the highlights.' \
  --output /outputs/flat.png
```

The evaluation downloads the same 50 ImgEdit inputs used on A100. The scorer sees the benchmark instructions before the launcher adds the color-grading instruction. [ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_flat_log_color
```
