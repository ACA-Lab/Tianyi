# VIBE Image Edit on MetaX C500

[VIBE](https://github.com/ai-forever/VIBE) uses Qwen3-VL to guide a Sana image editor. It fits the source to a supported aspect ratio and restores the original size after editing. The C500 launcher uses the A100 sampling configuration with BF16 weights, 20 steps, text guidance 4.5 and image guidance 1.2.

## Inference

Build the shared image from the repository root and select your card. Save a photograph as `outputs/park.jpg`. The first run downloads the [VIBE weights](https://huggingface.co/iitolstykh/VIBE-Image-Edit).

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/vibe_image_edit/run.sh \
  --image /outputs/park.jpg --prompt 'Cover the grass with fresh snow.' \
  --seed 42 --output /outputs/winter.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model vibe_image_edit
```

The [50-image ImgEdit evaluation](../../../../evaluation/imgedit/README.md) scored **0.730** on C500 and **0.750** on A100.
