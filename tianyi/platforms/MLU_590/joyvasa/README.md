# JoyVASA on MLU590

[JoyVASA](https://github.com/jdh-algo/JoyVASA) animates a portrait from a speech clip. It uses LivePortrait for rendering and XPose for animal landmarks. The launcher downloads the [pinned checkpoints](../../../models/joyvasa/config.json) from Hugging Face.

## Inference

Put the portrait and recording in `outputs/`. For a pet portrait, change `--animation-mode human` to `--animation-mode animal`.

```bash
bash tianyi/platforms/MLU_590/joyvasa/run.sh \
  --image /outputs/reference.png --audio /outputs/speech.wav --animation-mode human \
  --seed 42 --output /outputs/avatar.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model joyvasa
```

The [VBench I2V runner](../../../../evaluation/vbench_i2v/README.md) uses the same [speech clip](https://github.com/jdh-algo/JoyVASA/blob/916a90f8de490e8648fee460c1200bd5d9a795af/assets/examples/audios/joyvasa_003.wav) for all 15 images. The first five use animal mode and the remaining ten use human mode. Each video contains 321 frames at 25 fps with audio.
