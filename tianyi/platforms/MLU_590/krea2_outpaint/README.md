# Krea 2 Outpaint

这个 LoRA 在 Krea 2 Turbo 上按文字描述向右扩展图片。原图按比例缩放到左上角，以 32 像素的过渡区与扩展内容拼接。推理使用 BF16，768 × 512，采样 8 步，CFG 为 0。首次运行会自动下载 [Turbo 权重](https://modelscope.cn/models/krea/Krea-2-Turbo)和[作者的 LoRA](https://huggingface.co/yijunwang2/krea2-outpaint/tree/89693244a3d284d98083bd03c648e7b141298a65)。

将原图保存为 `outputs/input.png`，在仓库根目录运行：

```bash
tianyi/platforms/MLU_590/krea2_outpaint/run.sh --image /outputs/input.png \
  --prompt 'Continue the room to the right' --output /outputs/outpaint.png
```

评测使用固定的 50 条 ImgEdit 图像和指令，由 ImgEdit Judge 打分。

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model krea2_outpaint
```
