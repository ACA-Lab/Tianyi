# Qwen Image Edit Multiple Characters on MetaX C500

[Multiple Characters](https://huggingface.co/YaoJiefu/multiple-characters) edits a group portrait with the Multiple Characters adapter and [Lightning V1.1](https://huggingface.co/lightx2v/Qwen-Image-Lightning), both at scale 1.0. The runner fits the source within 768 × 768 using Lanczos and keeps its aspect ratio. It passes the original instruction to the model.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads [Qwen Image Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) and the adapter weights from Hugging Face.

Example input · [kitchen-00.jpg](../../../models/qwen_edit_multiple_characters/kitchen-00.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_multiple_characters/run.sh \
  --image /workspace/tianyi/models/qwen_edit_multiple_characters/kitchen-00.jpg \
  --prompt 'Add two people preparing breakfast together in the kitchen.' \
  --seed 42 --output /outputs/qwen_edit_multiple_characters.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits against the original instructions. Both platforms use BF16, sequential CPU offload and [the same settings](../../../models/qwen_edit_multiple_characters/config.json) for 768 × 768 output, 8 steps and true CFG 1.0.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_multiple_characters
```
