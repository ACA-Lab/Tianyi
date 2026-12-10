# LTX 2.3 IC-LoRA Ingredients

Generate a video with audio from a reference sheet and a text prompt. The
workflow uses one A100 with the shared CUDA 12.4 image. The launcher downloads
the LTX weights from Hugging Face.

Example input · [reference.jpg](reference.jpg)

```bash
bash tianyi/models/ltx23_ingredients/run.sh \
    --image /workspace/tianyi/models/ltx23_ingredients/reference.jpg \
    --prompt "A wide shot of a brown bear holding a fish in a river." \
    --seed 1107 --output /outputs/ingredients.mp4
```

Put local inputs in the repository's `outputs/` directory to use the
`/outputs` paths above.

```bash
python3 -m evaluation.ltx_ingredients.evaluate
```

The evaluation uses the 2026 Lightricks author example, with its original
reference sheet and prompt downloaded from the pinned
[ComfyUI workflow](https://github.com/Lightricks/ComfyUI-LTXVideo/blob/61ee82b23b18b6d7665c665bef47dbc270215f7d/example_workflows/2.3/LTX-2.3_ICLoRA_Ingredients_Single_Stage_Distilled.json).
For each of six reference attributes, it takes the best positive CLIP cosine
across 13 frames and subtracts the best paired negative cosine. The archived
mean margin is **0.07536890016247828**. This single example measures whether
the named ingredients appear in the video.
