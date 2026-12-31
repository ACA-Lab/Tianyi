# FlyMyAI Qwen Edit 2509 InScene on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) with the [LoRA](https://huggingface.co/flymy-ai/qwen-image-edit-2509-inscene-lora).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_inscene_2509/run.sh --image /outputs/input.jpg --prompt 'Place the object on a sunny balcony.' --output /outputs/edit.png
```

On the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests, the normalized Judge score was **0.740** on 910B and **0.752** on A100.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_inscene_2509
```
