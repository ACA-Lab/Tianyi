# Evt V4 Preview on MetaX C500

[Evt V4 Preview](https://huggingface.co/haor/Evt_V4-preview/tree/e15a21dec14e2555792dca28c19f5d6ba44c0bd6)
is a Stable Diffusion model fine-tuned for anime-style images. It uses the
[A100 settings](../../../models/evt_v4_preview/config.json) and the checkpoint's
PNDM scheduler for 50 steps at 512 × 512 with guidance 7.5. The text encoder
and U-Net use FP16 weights. The VAE decodes in FP32.

## Inference

[Build the shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the allocated card. The first run downloads
the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/evt_v4_preview/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for
each of the first 100 prompts with CPU seeds 42–141 and runs detection
on the C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model evt_v4_preview
```
