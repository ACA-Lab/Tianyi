# Glass Prism Kontext LoRA on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev) from ModelScope and the [LoRA](https://huggingface.co/drbaph/GlassPrism-kontext-LoRA) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/glass_prism_kontext_lora/run.sh --image /outputs/input.jpg --prompt 'Keep the shape and add reflections.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model glass_prism_kontext_lora
```
