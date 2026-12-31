# FlyMyAI Qwen Edit InScene on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) with the [LoRA](https://huggingface.co/flymy-ai/qwen-image-edit-inscene-lora).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_inscene/run.sh --image /outputs/input.jpg --prompt 'Place this on a marble counter.' --output /outputs/edit.png
```

The normalized Judge score on 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests was **0.762** on 910B and **0.770** on A100.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_inscene
```
