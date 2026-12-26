# Qwen Image Edit InScene on MetaX C500

[InScene](https://huggingface.co/peteromallet/Qwen-Image-Edit-InScene) places a subject in a new setting with the InScene 0.7 adapter. The runner resizes the RGB source to 512 × 512 and passes the original instruction to the model.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads [Qwen Image Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) and the adapter weights from Hugging Face.

Example input · [kitchen-00.jpg](../../../models/peteromallet_qwen_edit_inscene/kitchen-00.jpg)

```sh
bash tianyi/platforms/MUXI_C500/peteromallet_qwen_edit_inscene/run.sh \
  --image /workspace/tianyi/models/peteromallet_qwen_edit_inscene/kitchen-00.jpg \
  --prompt 'Show the kitchen from a closer angle.' \
  --seed 42 --output /outputs/peteromallet_qwen_edit_inscene.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits against the original instructions. Both platforms use BF16, sequential CPU offload and [the same settings](../../../models/peteromallet_qwen_edit_inscene/config.json) for 512 × 512 output, 50 steps and true CFG 4.0.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model peteromallet_qwen_edit_inscene
```
