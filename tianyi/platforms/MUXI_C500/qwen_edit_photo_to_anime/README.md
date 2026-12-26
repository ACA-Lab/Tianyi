# Qwen Photo to Anime on MetaX C500

[Photo to Anime](https://huggingface.co/autoweeb/Qwen-Image-Edit-2509-Photo-to-Anime/tree/2fdebf4e0c1ea04ef3037ff531bc5a4a3a842396) turns a photo into an anime illustration.
It uses [Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)
with a LoRA scale of 1. The pipeline uses BF16 and sequential CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads the weights from Hugging Face.

Example input · [portrait.jpg](../../../models/qwen_edit_photo_to_anime/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_photo_to_anime/run.sh \
  --image /workspace/tianyi/models/qwen_edit_photo_to_anime/portrait.jpg \
  --prompt 'Keep the expression and the pose.' \
  --seed 42 --output /outputs/edit.png
```

The runner fits the input within 512 × 512 using Lanczos resampling
and preserves the aspect ratio.
Sampling uses 20 steps, true CFG 4 and CPU-generated noise.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 edits with seeds
42–91. The normalized score was **0.698** on C500 and **0.698** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_photo_to_anime
```
