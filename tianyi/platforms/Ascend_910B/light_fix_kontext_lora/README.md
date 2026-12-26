# Light Fix Kontext LoRA on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev) from ModelScope and the [LoRA](https://huggingface.co/gokaygokay/Light-Fix-Kontext-Dev-LoRA) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/light_fix_kontext_lora/run.sh --image /outputs/input.jpg --prompt 'Match the lighting and soften the shadows.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model light_fix_kontext_lora
```
