# Qwen Edit 2511 Object Remover on MetaX C500

This adapter removes an object named in the instruction and reconstructs the exposed area.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
and the [adapter](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Object-Remover) from Hugging Face.

Example input · [castle.jpg](../../../models/qwen_edit_2511_object_remover/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_2511_object_remover/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_object_remover/castle.jpg \
  --prompt 'Remove the tallest tower from the castle.' \
  --seed 42 --output /outputs/result.png
```

Pass the full photo and describe the object to remove. The pipeline uses the negative prompt from the shared configuration.
The [shared configuration](../../../models/qwen_edit_2511_object_remover/config.json) uses 24 steps,
true CFG 4 and adapter weight 1. The BF16 pipeline produces a 768×768 image
with sequential CPU offload.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) evaluates the 50 fixed edits with CPU seeds 42 through 91.
The judge compares each result with the source image and editing instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_object_remover
```
