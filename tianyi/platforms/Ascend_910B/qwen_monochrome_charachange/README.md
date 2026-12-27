# Monochrome Charachange on Ascend 910B

The [LoRA](https://huggingface.co/nappa114514/Qwen-Image-Edit-2511-monochrome-charachange) uses the second image as the character reference. Save both files in `outputs/`.

```bash
bash tianyi/platforms/Ascend_910B/qwen_monochrome_charachange/run.sh --image /outputs/source.jpg /outputs/reference.jpg --prompt 'Replace the character in image1 with the character in image2.' --output /outputs/edit.png
python3 -m evaluation.character_replacement.evaluate_ascend910b --model qwen_monochrome_charachange
```
