# Qwen Image Edit Multiple Angles on MetaX C500

[Multiple Angles](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA) changes the viewpoint of a subject with the angles adapter at scale 1.0. The runner passes the original RGB image and instruction to the model without resizing the input.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node and save your input as `outputs/photo.jpg`. The launcher downloads [Qwen Image Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) and the adapter weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_2511_multiple_angles/run.sh \
  --image /outputs/photo.jpg --prompt "Show the subject from the left side." \
  --seed 42 --output /outputs/qwen_edit_2511_multiple_angles.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits against the original instructions. Both platforms use BF16, sequential CPU offload and [the same settings](../../../models/qwen_edit_2511_multiple_angles/config.json) for 768 × 768 output, 20 steps and true CFG 1.0.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_multiple_angles
```
