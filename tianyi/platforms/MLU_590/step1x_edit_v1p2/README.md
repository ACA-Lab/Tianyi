# Step1X-Edit-v1p2 on MLU590

[Step1X-Edit-v1p2](https://huggingface.co/stepfun-ai/Step1X-Edit-v1p2/tree/ca85b97fd19f2235dc0d6fd3633d1319f169e149) edits images from text instructions. This checkpoint uses BF16, 50 denoising steps and true CFG 6 with thinking and reflection enabled. It keeps idle modules in host memory and runs the model computations on MLU590.

## Inference

The launcher downloads the pinned checkpoint.

Example input · [castle.jpg](../../../models/step1x_edit_v1p2/castle.jpg)

```bash
tianyi/platforms/MLU_590/step1x_edit_v1p2/run.sh \
  --image /workspace/tianyi/models/step1x_edit_v1p2/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model step1x_edit_v1p2
```

The evaluator scores the first edited image for each of the 50 instructions. A100 scored 0.758 and the MLU590 run scored 0.754.
