# Anything to Real Characters on Ascend 910B

The runner downloads [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) and the [LoRA](https://huggingface.co/WarmBloodAban/Anything_to_Real_Characters_2511). It resizes the image to 512 × 512 and adds the LoRA trigger to the prompt.

```sh
tianyi/platforms/Ascend_910B/qwen_edit_2511_real_characters/run.sh \
  --image /outputs/input.jpg --prompt "Keep the original pose." --seed 42 --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_2511_real_characters
```

[ImgEdit Judge](https://huggingface.co/datasets/sysuyy/ImgEdit) scored the 50 edits **0.740** (A100 **0.758**).
