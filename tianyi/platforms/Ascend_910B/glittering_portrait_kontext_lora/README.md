# Glittering Portrait Kontext LoRA on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner loads [Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev) and the [Glittering Portrait LoRA](https://huggingface.co/ilkerzgi/Glittering-Portrait-Kontext-Dev-Lora).

```bash
bash tianyi/platforms/Ascend_910B/glittering_portrait_kontext_lora/run.sh --image /outputs/input.jpg --prompt 'Add silver glitter to the portrait.' --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model glittering_portrait_kontext_lora
```
