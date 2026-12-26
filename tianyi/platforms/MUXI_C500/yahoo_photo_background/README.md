# Yahoo Photo Background Generation on MetaX C500

[Yahoo's model](https://huggingface.co/yahoo-inc/photo-background-generation) replaces a background while preserving the foreground subject. The launcher centers the photo on a 512 × 512 canvas and uses [InSPyReNet](https://github.com/plemeri/transparent-background) on CPU to predict the foreground. The inverted mask guides both inpainting and ControlNet on C500.

## Inference

[Build the shared image](../README.md#setup) from the repository root, select a card. Both models download automatically. The FP32 pipeline runs 20 UniPC steps with guidance 7.5 and ControlNet scale 1.

Example input · [portrait.jpg](../../../models/yahoo_photo_background/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/yahoo_photo_background/run.sh \
  --image /workspace/tianyi/models/yahoo_photo_background/portrait.jpg \
  --prompt 'Isolate the person from the background.' \
  --seed 42 --output /outputs/window.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model yahoo_photo_background
```

The [50-image ImgEdit evaluation](../../../../evaluation/imgedit/README.md) scored **0.478** on C500 and **0.486** on A100.
