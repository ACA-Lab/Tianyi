# LHM-1B-HF

LHM 从单张全身照重建 40,000 个高斯点，输出 PLY。MLU590 使用官方 Hugging Face 权重，Sapiens 和 ArcFace 使用作者的先验文件。具备[先验文件使用权限](../../../models/lhm_priors.md)后，在本机准备依赖：

```bash
LHM_SOURCE="${HF_HOME:-$HOME/.cache/huggingface}/tianyi/lhm/LHM" bash scripts/prepare_lhm.sh
```

Example input · [full-person.jpg](../../../models/lhm_1b_hf/full-person.jpg)

```bash
tianyi/platforms/MLU_590/lhm_1b_hf/run.sh \
  --image /workspace/tianyi/models/lhm_1b_hf/full-person.jpg \
  --output /outputs/lhm_1b_hf.ply --seed 42
```

评测从 HSRD-100 下载同一人物的两次扫描。MLU590 重建后，CPU 渲染四个视角，报告正面与参考图的前景 CLIP 余弦相似度。[评测协议](../../../../evaluation/hsrd_appearance/README.md)

```bash
python3 evaluation/hsrd_appearance/evaluate_MLU590.py --model lhm_1b_hf
```
