# Qwen-Image-Edit-2511 SDNQ

Edit a reference image with the UINT4 rank-128 SDNQ checkpoint using the
author's ComfyUI loader. The workflow runs on one A100 and samples with
Euler at 20 steps, CFG 2.5, and INT8 matrix multiplication. The launcher
retrieves the pinned weights and nodes.

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/qwen_image_edit_2511_sdnq/run.sh \
    --image /workspace/tianyi/models/qwen_image_edit_2511_sdnq/castle.jpg --prompt "Render this scene in claymation style." \
    --seed 42 --output outputs/edited.png
```

```bash
python3 -m evaluation.imgedit.evaluate --model qwen_image_edit_2511_sdnq
```

The archived fixed 50-image ImgEdit score was **3.70 / 5 = 0.74**.
[Weights](https://huggingface.co/kanttouchthis/Qwen-Image-Edit-2511-ComfyUI-SDNQ/tree/82dd404592f0461cd708e53c0b1b045a71c88d1e) · [Loader](https://github.com/kanttouchthis/ComfyUI-SDNQ/tree/911fe65f103870901e41058e1cd5b9bdcb85bf11)
