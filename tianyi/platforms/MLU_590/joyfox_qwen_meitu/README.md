# Qwen-Image-Edit-MeiTu

MeiTu 是 joyfox 发布的 Qwen 图像编辑模型。推理使用 FP8 权重和四步 Lightning LoRA，按文本编辑原图。输入的长边缩放到 1152 像素，保持长宽比，尺寸向上取整到 16 的倍数。采样使用 Euler、simple 调度、CFG 1 和 AuraFlow shift 3.1。

首次运行会下载 [MeiTu 权重](https://huggingface.co/joyfox/Qwen-Image-Edit-MeiTu/tree/511dbfc6e1f1a9cab8fbb46c710b9d493bd7036c)和[工作流配置](../../../models/joyfox_qwen_meitu/config.json)所列的编码器、VAE 和 LoRA。

Example input · [portrait.jpg](../../../models/joyfox_qwen_meitu/portrait.jpg)

```bash
tianyi/platforms/MLU_590/joyfox_qwen_meitu/run.sh \
  --image /workspace/tianyi/models/joyfox_qwen_meitu/portrait.jpg \
  --prompt 'Keep the natural skin texture and soften the shadows.' \
  --output /outputs/edited.png
```

用固定的 50 条图像和指令运行 ImgEdit 评测。[评测协议](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model joyfox_qwen_meitu
```
