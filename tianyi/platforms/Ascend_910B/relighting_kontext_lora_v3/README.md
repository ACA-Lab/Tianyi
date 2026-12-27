# Relighting Kontext LoRA v3 on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev) from ModelScope and the [LoRA](https://huggingface.co/kontext-community/relighting-kontext-dev-lora-v3) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/relighting_kontext_lora_v3/run.sh --image /outputs/input.jpg --prompt 'Light the scene with soft morning sunlight.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model relighting_kontext_lora_v3
```
