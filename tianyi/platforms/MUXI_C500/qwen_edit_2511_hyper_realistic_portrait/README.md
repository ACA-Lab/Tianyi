# Qwen Edit 2511 Hyper-Realistic Portrait on MetaX C500

The portrait adapter converts a face illustration into a photographic portrait.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
and the [adapter](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Hyper-Realistic-Portrait) from Hugging Face.

Example input · [portrait.jpg](../../../models/qwen_edit_2511_hyper_realistic_portrait/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_2511_hyper_realistic_portrait/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_hyper_realistic_portrait/portrait.jpg \
  --prompt 'Keep the natural skin texture and soften the shadows.' \
  --seed 42 --output /outputs/result.png
```

The script resizes the input to 512×512 and adds the portrait instruction.
The [shared configuration](../../../models/qwen_edit_2511_hyper_realistic_portrait/config.json) uses 16 steps,
true CFG 4 and adapter weight 1. The BF16 pipeline produces a 512×512 image
with sequential CPU offload.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) evaluates the 50 fixed edits with CPU seeds 42 through 91.
The judge compares each result with the source image and editing instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_hyper_realistic_portrait
```
