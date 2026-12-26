# Qwen-Image-Edit-MeiTu

MeiTu 是 joyfox 发布的 Qwen 图像编辑模型。推理使用 FP8 权重和四步 Lightning LoRA，按文本编辑原图。输入的长边缩放到 1152 像素，保持长宽比，尺寸向上取整到 16 的倍数。采样使用 Euler、simple 调度、CFG 1 和 AuraFlow shift 3.1。

将图片放在 `outputs/input.jpg`。首次运行会下载 [MeiTu 权重](https://huggingface.co/joyfox/Qwen-Image-Edit-MeiTu/tree/511dbfc6e1f1a9cab8fbb46c710b9d493bd7036c)和[工作流配置](../../../models/joyfox_qwen_meitu/config.json)所列的编码器、VAE 和 LoRA。

```bash
tianyi/platforms/MLU_590/joyfox_qwen_meitu/run.sh --image /outputs/input.jpg \
  --prompt 'Change the background to a garden' --output /outputs/edited.png
```

用固定的 50 条图像和指令运行 ImgEdit 评测。[评测协议](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model joyfox_qwen_meitu
```
