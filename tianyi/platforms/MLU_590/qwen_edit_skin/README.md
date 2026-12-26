# Qwen Edit Skin on MLU590

[Qwen Edit Skin](https://huggingface.co/tlennon-ie/qwen-edit-skin) is a LoRA for restoring skin texture in portraits. The launcher downloads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) and the [step 2750 adapter](../../../models/qwen_edit_skin/config.json) from Hugging Face. The pipeline stays on one MLU. Attention processes 512 queries at a time while keeping all text and image keys.

## Inference

Save an RGB portrait as `outputs/portrait.jpg`. The pipeline resizes it to 512 × 512, prepends the author's skin-detail instruction and runs 12 steps with true CFG 4 and LoRA strength 0.8.

```sh
bash tianyi/platforms/MLU_590/qwen_edit_skin/run.sh \
  --image /outputs/portrait.jpg --prompt "Keep the original lighting and expression" \
  --seed 42 --output /outputs/portrait.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_skin
```

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 edits with seeds 42–91. The judge reads the original instructions and scores each edit on three dimensions. Results are saved to `outputs/qwen_edit_skin/imgedit50-mlu590/metrics.json`.
