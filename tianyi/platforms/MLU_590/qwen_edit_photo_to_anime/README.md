# Qwen Edit 2509 Photo to Anime on MLU590

[Photo to Anime](https://huggingface.co/autoweeb/Qwen-Image-Edit-2509-Photo-to-Anime)
is a LoRA that redraws a photograph in an anime style. The runner downloads
Qwen Image Edit 2509 and the LoRA from Hugging Face and keeps the pipeline
on one MLU590. It fits the RGB input inside 512 × 512 without cropping and
generates a 512 × 512 image in BF16 with 20 steps, true CFG 4 and LoRA weight 1.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). Run from the repository root.

Example input · [portrait.jpg](../../../models/qwen_edit_photo_to_anime/portrait.jpg)

```bash
tianyi/platforms/MLU_590/qwen_edit_photo_to_anime/run.sh \
  --image /workspace/tianyi/models/qwen_edit_photo_to_anime/portrait.jpg \
  --prompt 'Keep the expression and the pose.' \
  --seed 42 --output /outputs/anime.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) downloads the 50 reference
images and instructions, generates one edit per image and scores each edit
with the same judge and rubric as the A100 run.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_photo_to_anime
```
