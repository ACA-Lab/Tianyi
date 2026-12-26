# Fluffy Kontext LoRA on Ascend 910B

Save a photo as `outputs/input.jpg`. Accept the [Kontext license](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) and sign in to Hugging Face to download the [weights](../../../models/fluffy_kontext_lora/config.json).

```bash
bash tianyi/platforms/Ascend_910B/fluffy_kontext_lora/run.sh --image /outputs/input.jpg --prompt 'a red toy car' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model fluffy_kontext_lora
```
