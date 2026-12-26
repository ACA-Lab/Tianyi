# Anything F222 Elysium on MetaX C500

[Anything F222 Elysium](https://huggingface.co/NUROISEA/anything-mix#anything-f222-15-elysiumv2-10ckpt)
is a Stable Diffusion checkpoint for anime illustrations. The first run
downloads the merged checkpoint and [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
from Hugging Face.

## Generate an image

Set `MUXI_RENDER_DEVICE` to your assigned render node. Build the shared
image from the repository root.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/anything_f222_elysium/run.sh \
  --prompt "a small bookshop on a rainy evening" --seed 42 \
  --output /outputs/anything_f222_elysium/bookshop.png
```

The runner follows the author's sample settings with 20 Euler steps at
512 × 768 and guidance 7. Diffusers uses `clip_skip=1` for the positive
prompt and the default layer for the empty negative prompt. The text encoder
and U-Net run in FP16 and the VAE decodes in FP32.

## Evaluate on GenEval

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_f222_elysium
```

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#anything-f222-elysium) uses 100 unchanged prompts,
an empty negative prompt and CPU seeds 42–141. The CPU detector scores
single-object and two-object accuracy separately.
