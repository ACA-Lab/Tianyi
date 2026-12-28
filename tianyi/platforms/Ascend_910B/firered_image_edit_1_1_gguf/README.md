# FireRed Image Edit 1.1 Q4_K_M on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [GGUF weights](https://huggingface.co/vantagewithai/FireRed-Image-Edit-1.1-GGUF), [text encoder](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI) and [VAE](https://huggingface.co/Comfy-Org/Qwen-Image).

```sh
tianyi/platforms/Ascend_910B/firered_image_edit_1_1_gguf/run.sh --image /outputs/input.jpg \
  --prompt "Turn the photo into a watercolor." --seed 42 --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model firered_image_edit_1_1_gguf
```

[ImgEdit Judge](https://huggingface.co/datasets/sysuyy/ImgEdit) scored the 50 edits **0.758** (A100 **0.790**).
