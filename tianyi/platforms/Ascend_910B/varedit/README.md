# VAREdit on Ascend 910B

The [512 px preset](../../../models/varedit/config.json) uses [VAREdit 2B and Flan-T5 XL](https://huggingface.co/HiDream-ai/VAREdit) with the [Infinity VAE](https://huggingface.co/FoundationVision/Infinity).

Save a photo as `outputs/input.jpg`. For evaluation, follow the [ImgEdit setup](../../../../evaluation/imgedit/).

```bash
bash tianyi/platforms/Ascend_910B/varedit/run.sh --image /outputs/input.jpg --prompt 'Change the jacket to red.' --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model varedit
```
