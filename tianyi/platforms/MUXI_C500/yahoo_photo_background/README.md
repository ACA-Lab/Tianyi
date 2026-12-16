# Yahoo Photo Background Generation on MetaX C500

[Yahoo's model](https://huggingface.co/yahoo-inc/photo-background-generation) replaces a background while preserving the foreground subject. The launcher centers the photo on a 512 × 512 canvas and uses [InSPyReNet](https://github.com/plemeri/transparent-background) on CPU to predict the foreground. The inverted mask guides both inpainting and ControlNet on C500.

## Inference

Build the shared image from the repository root, select a card and save a photo as `outputs/vase.jpg`. Both models download automatically. The FP32 pipeline runs 20 UniPC steps with guidance 7.5 and ControlNet scale 1.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/yahoo_photo_background/run.sh \
  --image /outputs/vase.jpg --prompt 'A vase on a wooden table by a window.' \
  --seed 42 --output /outputs/window.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model yahoo_photo_background
```

The [50-image ImgEdit evaluation](../../../../evaluation/imgedit/README.md) scored **0.478** on C500 and **0.486** on A100.
