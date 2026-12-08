# BrushEdit on MLU590

BrushEdit uses BrushNetX to edit an image from a text instruction and an optional
mask. The shared MLU590 image uses the author's Diffusers fork and the same
FP16 weights and 50-step UniPC schedule as A100. It downloads BrushNetX and
DreamShaper 8 on first use. [Author code](https://github.com/TencentARC/BrushEdit) · [Pinned weights](https://huggingface.co/TencentARC/BrushEdit/tree/7e00da078a956ba2a9c2c91807c1f126b51489e6)

```bash
bash tianyi/platforms/MLU_590/brushedit/run.sh \
    --image /outputs/input.png \
    --prompt "Make the jacket red" --seed 42 --output /outputs/edit.png
```

JSONL requests can include a grayscale `mask` path. A white mask marks the
editable region. The 50-case ImgEdit evaluation edits the full image.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model brushedit
```
