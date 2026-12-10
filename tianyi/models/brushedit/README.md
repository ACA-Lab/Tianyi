# BrushEdit

The A100 route uses BrushNetX with DreamShaper 8, FP16, 50 UniPC steps and the author's blending. ImgEdit50 uses a white mask at the original image dimensions. JSONL requests may supply a grayscale `mask` path to limit the edit region. [Author code](https://github.com/TencentARC/BrushEdit/tree/0f415c52aa306b5d53f5cb54045fba4fe521fed5) · [Checkpoints and settings](config.json) · [Author license](https://github.com/TencentARC/BrushEdit/blob/0f415c52aa306b5d53f5cb54045fba4fe521fed5/LICENSE)

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/brushedit/run.sh --image /workspace/tianyi/models/brushedit/castle.jpg \
    --prompt "Transfer the image into a hand-sculpted claymation style." \
    --output /outputs/edited.png
python3 evaluation/imgedit/evaluate.py --model brushedit
```

The archived ImgEdit50 Judge score is **0.462** after dividing the 1–5 mean by 5.
