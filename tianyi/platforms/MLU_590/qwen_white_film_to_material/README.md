# Qwen White Film to Material on MLU590

This LoRA applies a material described by the prompt to an object in a white render.
Inference uses the Qwen Image Edit base, the material adapter and the
8-step Lightning V1.1 adapter. Both adapters are applied at weight 1.
The script downloads all three from Hugging Face using the same revisions as
A100. [Weights and sampling settings](../../../models/qwen_white_film_to_material/README.md)

The input is resized to fit within 768 × 768, preserving its aspect ratio.
The model renders at 768 × 768 with true CFG 1.

Example input · [mug.png](../../../models/qwen_white_film_to_material/mug.png)

```sh
MLU_CARD=0 tianyi/platforms/MLU_590/qwen_white_film_to_material/run.sh \
  --image /workspace/tianyi/models/qwen_white_film_to_material/mug.png \
  --prompt 'Render this mug in brushed brass.' \
  --seed 42 --output /outputs/material.png
```

The evaluation uses the 50 ImgEdit fixtures and the slow Judge processor.
[ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

```sh
MLU_CARD=0 python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_white_film_to_material
```
