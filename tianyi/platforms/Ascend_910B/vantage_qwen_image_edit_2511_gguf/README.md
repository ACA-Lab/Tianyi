# Vantage Qwen-Image-Edit-2511 Q4_K_M on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [GGUF weights](https://huggingface.co/vantagewithai/Qwen-Image-Edit-2511-GGUF), [text encoder](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI) and [VAE](https://huggingface.co/circlestone-labs/Anima).

```sh
tianyi/platforms/Ascend_910B/vantage_qwen_image_edit_2511_gguf/run.sh --image /outputs/input.jpg \
  --prompt "Turn the photo into a watercolor." --seed 42 --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model vantage_qwen_image_edit_2511_gguf
```

[ImgEdit Judge](https://huggingface.co/datasets/sysuyy/ImgEdit) scored the 50 edits **0.764** (A100 **0.762**).
