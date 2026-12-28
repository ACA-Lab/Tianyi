# Step1X-Edit i1258 on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Step1X-Edit](https://huggingface.co/stepfun-ai/Step1X-Edit) and [Qwen2.5-VL-7B](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) at the [A100 revisions](../../../models/step1x_edit_i1258/config.json).

```bash
bash tianyi/platforms/Ascend_910B/step1x_edit_i1258/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor.' --output /outputs/edit.png
```

Evaluate all 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model step1x_edit_i1258
```
