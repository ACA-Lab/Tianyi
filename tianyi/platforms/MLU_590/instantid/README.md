# InstantID

InstantID 用参考人脸的特征和关键点约束 SDXL，按文本生成同一人物的新图。MLU590 推理使用 FP16，输出为 768 × 768，采样 25 步，CFG 为 5，ControlNet 和 IP-Adapter 的强度均为 0.8。首次运行会从 Hugging Face 和 ModelScope 下载[配置](config.json)中固定的权重。

```bash
mkdir -p outputs/instantid
curl -fsSL 'https://raw.githubusercontent.com/instantX-research/InstantID/2145b67f9607da6234702063692330185f374486/examples/yann-lecun_resize.jpg' \
  -o outputs/instantid/reference.jpg
TIANYI_OUTPUT_DIR="$PWD/outputs/instantid" tianyi/platforms/MLU_590/instantid/run.sh \
  --image /outputs/reference.jpg \
  --prompt 'A studio portrait in soft light' --output /outputs/portrait.png
```

评测使用作者示例中的固定人脸和 100 条 COCO val2014 人物描述。生成在 MLU590 上运行，CPU 上的 InsightFace 计算人脸特征余弦相似度，未检测出人脸的样本计 0 分。[作者实现](https://github.com/instantX-research/InstantID/tree/2145b67f9607da6234702063692330185f374486) · [COCO Captions](https://cocodataset.org/#captions-2015)

```bash
python3 evaluation/coco_face_identity/evaluate_MLU590.py --model instantid
```
