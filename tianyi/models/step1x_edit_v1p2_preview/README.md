# Step1X-Edit v1.2 Preview

M001965 edits an RGB image from a text instruction. The A100 run used BF16 weights with model CPU offload, 28 steps and true CFG 4. Its Diffusers fork runs both thinking and reflection. The scored output is the first image in `result.images`. [Checkpoint](https://huggingface.co/stepfun-ai/Step1X-Edit-v1p2-preview/tree/f77b8edcde2d8fad57e6c515439e1a242e2e748e) · [Author pipeline](https://github.com/Peyton-Chen/diffusers/tree/f0b0d815162c88a4d5f6feadfbc4a9e15a076387/src/diffusers/pipelines/step1x_edit)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/step1x_edit_v1p2_preview/run.sh \
  --image /workspace/tianyi/models/step1x_edit_v1p2_preview/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model step1x_edit_v1p2_preview
```

The archived ImgEdit-Bench run scored all 50 original instructions using seeds 42–91. Its judge mean was **3.73/5 = 0.746**, including 13 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
