# Step1X-Edit v1.2

M001964 edits an RGB image from a text instruction. The A100 run used BF16 weights with model CPU offload, 50 steps and true CFG 6. Its Diffusers fork runs both thinking and reflection. The scored output is the first image in `result.images`. [Checkpoint](https://huggingface.co/stepfun-ai/Step1X-Edit-v1p2/tree/ca85b97fd19f2235dc0d6fd3633d1319f169e149) · [Author pipeline](https://github.com/Peyton-Chen/diffusers/tree/f5f1c98fa00cb4d0479af1b1b1c17d724345963a/src/diffusers/pipelines/step1x_edit)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/step1x_edit_v1p2/run.sh \
  --image /workspace/tianyi/models/step1x_edit_v1p2/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model step1x_edit_v1p2
```

The archived ImgEdit-Bench run scored all 50 original instructions using seeds 42–91. Its judge mean was **3.79/5 = 0.758**, including 18 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
