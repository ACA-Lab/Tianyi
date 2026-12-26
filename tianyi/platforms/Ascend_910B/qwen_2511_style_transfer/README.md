# Qwen-Image-Edit-2511 Style Transfer on Ascend 910B

Save the source and reference as `outputs/input.jpg` and `outputs/reference.jpg`. The runner downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) with the [LoRA](https://huggingface.co/dx8152/Qwen-Image-Edit-2511-Style-Transfer).

```bash
bash tianyi/platforms/Ascend_910B/qwen_2511_style_transfer/run.sh --image /outputs/input.jpg /outputs/reference.jpg --prompt 'Change the style of Figure 1 to the style of Figure 2.' --output /outputs/edit.png
```

Score 50 [PST50](../../../../evaluation/pst50/) pairs with ImgEdit Judge.

```bash
python3 -m evaluation.pst50.evaluate_ascend910b --model qwen_2511_style_transfer
```
