# Kolors Inpainting on Ascend 910B

[RMBG-2.0](https://huggingface.co/1038lab/RMBG-2.0) finds the background on CPU. [Kolors Inpainting](https://huggingface.co/Kwai-Kolors/Kolors-Inpainting) replaces it using the [A100 sampling settings](../../../models/kolors_inpainting/config.json).

Save the source image as `outputs/input.jpg`. To evaluate, use the [ImgEdit subset](../../../../evaluation/imgedit/).

```bash
bash tianyi/platforms/Ascend_910B/kolors_inpainting/run.sh --image /outputs/input.jpg --prompt 'A beach with white sand and a calm sea.' --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model kolors_inpainting
```
