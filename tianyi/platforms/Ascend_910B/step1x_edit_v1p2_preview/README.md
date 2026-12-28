# Step1X-Edit v1.2 Preview on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Step1X-Edit v1.2 Preview](https://huggingface.co/stepfun-ai/Step1X-Edit-v1p2-preview) and runs 28 steps with thinking and reflection enabled.

```bash
tianyi/platforms/Ascend_910B/step1x_edit_v1p2_preview/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor.' --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model step1x_edit_v1p2_preview
```

On 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests, the normalized score was **0.754** on 910B and **0.746** on A100.
