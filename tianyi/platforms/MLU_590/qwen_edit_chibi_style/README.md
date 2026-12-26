# Qwen Edit 2509 Chibi Style on MLU590

This LoRA turns image subjects into 3D chibi characters. The runner downloads the pinned Qwen Image Edit 2509 base and LoRA from Hugging Face. It center-crops the source to 512 × 512 and adds the author's trigger phrase. It samples at 1024 × 1024 with 25 steps, true CFG 5 and a generator on the accelerator. [Author example](https://huggingface.co/rsshekhawat/Qwen-Edit-3DChibi-LoRA)

Put the source in `outputs` and run from the repository root with the shared MLU590 image.

```bash
tianyi/platforms/MLU_590/qwen_edit_chibi_style/run.sh \
  --image /outputs/portrait.jpg --prompt "Keep the pose and background." \
  --seed 42 --output /outputs/chibi.png
```

The evaluation downloads the same 50 ImgEdit inputs used on A100. [ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_chibi_style
```
