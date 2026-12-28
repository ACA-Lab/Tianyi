# Qwen Edit 2509 Chibi Style on Ascend 910B

Save a portrait as `outputs/portrait.jpg`. The runner downloads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) and the [Chibi LoRA](https://huggingface.co/rsshekhawat/Qwen-Edit-3DChibi-LoRA). It center-crops the image to 512 × 512 and adds `3D Chibi Style` to the prompt.

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_chibi_style/run.sh --image /outputs/portrait.jpg --prompt 'Turn the person into a chibi figure.' --output /outputs/chibi.png
```

Score the first 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with their original prompts.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_chibi_style
```
