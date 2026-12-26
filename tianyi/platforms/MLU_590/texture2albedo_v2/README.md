# Texture2Albedo v2

Texture2Albedo v2 is a [LoRA](https://huggingface.co/paom/texture2albedo-v2/tree/49ecbbf34468ebe2c943eeaec24b4f14c62f2d49)
for recovering surface color from an RGB image with the distilled
[FLUX.2 Klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/92196c8e11f7b6cf2b7493e037d8c5345c559216)
base. The editor follows the author's custom-prompt route. It works at
1024 × 1024 with four steps and guidance 1, then restores the source size.

The launcher downloads the pinned weights to the shared Hugging Face cache.

Example input · [warm-studio.jpg](../../../models/texture2albedo_v2/warm-studio.jpg)

```sh
bash tianyi/platforms/MLU_590/texture2albedo_v2/run.sh \
  --image /workspace/tianyi/models/texture2albedo_v2/warm-studio.jpg \
  --prompt 'Remove shadows and recover the surface colors.' \
  --seed 42 --output /outputs/albedo.png
```

The [ImgEdit evaluator](../../../../evaluation/imgedit/README.md) prepares and
scores the same 50 edits as the A100 run.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model texture2albedo_v2
```
