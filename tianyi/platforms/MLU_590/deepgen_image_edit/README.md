# DeepGen 1.0 image editing on MLU590

[DeepGen](https://huggingface.co/deepgenteam/DeepGen-1.0-diffusers) edits an RGB image from a text instruction. The MLU590 runner packs vision patches in two stages to keep the same token order as A100. It uses the [shared configuration](../../../models/deepgen_image_edit/config.json) with BF16, SDPA, 50 steps and guidance 4.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the model from Hugging Face.

Example input · [castle.jpg](../../../models/deepgen_image_edit/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/deepgen_image_edit/run.sh \
  --image /workspace/tianyi/models/deepgen_image_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/watercolor.png
```

## ImgEdit

Generate the 50 edits on MLU590 at 512 × 512.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model deepgen_image_edit
```

Both platforms used the [same A100 judge](../../../../evaluation/imgedit/README.md). Share the output directory with the A100 host or copy it there, then run the command printed by the evaluator from the repository root.

```bash
TIANYI_OUTPUT_DIR="$PWD/outputs/deepgen_image_edit/imgedit50-mlu590" \
  scripts/run_a100.sh a100-cu124-imgedit-eval python -m evaluation.imgedit._judge
```
