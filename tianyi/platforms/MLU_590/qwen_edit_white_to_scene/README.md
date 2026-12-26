# Qwen Image Edit 2509 White to Scene on MLU590

This LoRA places a product photographed on a white background into a scene described by a prompt.
Inference uses the Qwen Image Edit 2509 base, the White to Scene adapter and the
8-step Lightning V1.1 adapter. Both adapters are applied at weight 1.
The script downloads all three from Hugging Face using the same revisions as
A100. [Weights and sampling settings](../../../models/qwen_edit_white_to_scene/README.md)

The input is resized to fit within 768 × 768, preserving its aspect ratio.
The model renders at 768 × 768 with true CFG 1.

Example input · [mug.png](../../../models/qwen_edit_white_to_scene/mug.png)

```sh
MLU_CARD=0 tianyi/platforms/MLU_590/qwen_edit_white_to_scene/run.sh \
  --image /workspace/tianyi/models/qwen_edit_white_to_scene/mug.png \
  --prompt 'Place the mug on a wooden table near a window.' \
  --seed 42 --output /outputs/scene.png
```

The evaluation uses the 50 ImgEdit fixtures and the slow Judge processor.
[ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

```sh
MLU_CARD=0 python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_white_to_scene
```
