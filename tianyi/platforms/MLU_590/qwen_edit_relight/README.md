# Qwen Image Edit 2509 Relight on MLU590

This LoRA changes the lighting in an image while retaining the subject and scene.
Inference uses the Qwen Image Edit 2509 base, the Relight adapter and the
8-step Lightning V1.1 adapter. Both adapters are applied at weight 1.
The script downloads all three from Hugging Face using the same revisions as
A100. [Weights and sampling settings](../../../models/qwen_edit_relight/README.md)

The input is resized to fit within 896 × 512, preserving its aspect ratio.
The model renders at 896 × 512 with true CFG 1.

Example input · [portrait.jpg](../../../models/qwen_edit_relight/portrait.jpg)

```sh
MLU_CARD=0 tianyi/platforms/MLU_590/qwen_edit_relight/run.sh \
  --image /workspace/tianyi/models/qwen_edit_relight/portrait.jpg \
  --prompt 'Light the face with soft daylight from the left.' \
  --seed 42 --output /outputs/relit.png
```

The evaluation uses the 50 ImgEdit fixtures and the slow Judge processor.
[ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

```sh
MLU_CARD=0 python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_relight
```
