# Qwen Edit 2509 Upscale LoRA on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [GGUF model](https://huggingface.co/unsloth/Qwen-Image-Edit-2509-GGUF), [Upscale LoRAs](https://huggingface.co/vafipas663/Qwen-Edit-2509-Upscale-LoRA), [Lightning adapter](https://huggingface.co/lightx2v/Qwen-Image-Lightning), [text encoder](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI) and [VAE](https://huggingface.co/circlestone-labs/Anima).

```bash
bash tianyi/platforms/Ascend_910B/qwen_edit_2509_upscale_lora/run.sh \
  --image /outputs/input.jpg --prompt 'Sharpen the details in the photo.' \
  --seed 42 --output /outputs/edit.png
```

Score 50 edits with [ImgEdit Judge](https://huggingface.co/datasets/sysuyy/ImgEdit).

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model qwen_edit_2509_upscale_lora
```
