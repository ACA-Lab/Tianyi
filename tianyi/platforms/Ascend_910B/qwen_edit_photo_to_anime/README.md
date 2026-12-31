# Qwen Edit 2509 Photo to Anime on Ascend 910B

Save a photo as `outputs/input.jpg`. [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) and the [LoRA](https://huggingface.co/autoweeb/Qwen-Image-Edit-2509-Photo-to-Anime) download on first use.

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_photo_to_anime/run.sh --image /outputs/input.jpg --prompt 'Draw the scene in anime style.' --output /outputs/edit.png
```

On the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests, the normalized Judge score was **0.688** on 910B and **0.698** on A100.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_photo_to_anime
```
