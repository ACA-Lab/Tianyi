# Qwen Image Edit Anything to Real Characters on MetaX C500

[Anything to Real Characters](https://huggingface.co/WarmBloodAban/Anything_to_Real_Characters_2511) renders illustrated characters as photographs. The runner resizes the image to 512 × 512 and adds the prefix `transform the image to realistic photograph` for generation only.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads [Qwen Image Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) and the adapter weights from Hugging Face.

Example input · [avatar.png](../../../models/qwen_edit_2511_real_characters/avatar.png)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_2511_real_characters/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_real_characters/avatar.png \
  --prompt 'Render this illustration as a photograph. Keep the pose.' \
  --seed 42 --output /outputs/qwen_edit_2511_real_characters.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits against the original instructions. Both platforms use BF16, sequential CPU offload and [the same settings](../../../models/qwen_edit_2511_real_characters/config.json) for 512 × 512 output, 16 steps and true CFG 4.0.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_real_characters
```
