# Qwen Edit 2511 Object Remover v2 on MetaX C500

Object Remover v2 uses a red highlight to locate the object to erase.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
and the [adapter](https://huggingface.co/prithivMLmods/QIE-2511-Object-Remover-v2) from Hugging Face.

Example input · [marked-sign.png](../../../models/qwen_edit_object_remover_v2/marked-sign.png)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_object_remover_v2/run.sh \
  --image /workspace/tianyi/models/qwen_edit_object_remover_v2/marked-sign.png \
  --prompt 'Remove the marked sign and keep the bench.' \
  --seed 42 --output /outputs/result.png
```

Mark the object in red before saving the input. The adapter supplies the removal instruction and the pipeline keeps the full RGB image.
The [shared configuration](../../../models/qwen_edit_object_remover_v2/config.json) uses 20 steps,
true CFG 4 and adapter weight 1. The BF16 pipeline produces a 768×768 image
with sequential CPU offload.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) evaluates the 50 fixed edits with CPU seeds 42 through 91.
The judge compares each result with the source image and editing instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_object_remover_v2
```
