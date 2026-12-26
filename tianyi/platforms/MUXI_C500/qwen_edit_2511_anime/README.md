# Qwen Edit 2511 Anime on MetaX C500

This adapter redraws a photo in an anime style while following the editing instruction.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
and the [adapter](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Anime) from Hugging Face.

Example input · [castle.jpg](../../../models/qwen_edit_2511_anime/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_2511_anime/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_anime/castle.jpg \
  --prompt 'Give the castle an anime background style.' \
  --seed 42 --output /outputs/result.png
```

The adapter adds the style prefix to the prompt and keeps the full input image.
The [shared configuration](../../../models/qwen_edit_2511_anime/config.json) uses 20 steps,
true CFG 1 and adapter weight 1. The BF16 pipeline produces a 768×768 image
with sequential CPU offload.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) evaluates the 50 fixed edits with CPU seeds 42 through 91.
The judge compares each result with the source image and editing instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_anime
```
