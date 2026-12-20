# JoyVASA on MetaX C500

[JoyVASA](https://github.com/jdh-algo/JoyVASA) animates a human or animal portrait from a speech recording. It uses Chinese HuBERT to encode the audio and LivePortrait to render the video. On C500, the animal landmark detector uses the authors' PyTorch implementation of XPose attention.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. Put a portrait and a speech clip in `outputs/`. The launcher fetches the [same Hugging Face weights as A100](../../../models/joyvasa/config.json).

```bash
bash tianyi/platforms/MUXI_C500/joyvasa/run.sh \
  --image /outputs/reference.png --audio /outputs/speech.wav \
  --animation-mode human --seed 42 --output /outputs/avatar.mp4
```

Use `--animation-mode animal` for an animal portrait. To try the authors' speech clip, replace `--audio /outputs/speech.wav` with `--author-audio`.

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) pairs the same speech clip with five animal and ten human portraits. Both platforms use FP32, 50 steps, guidance 2.0 and seeds 42–56.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model joyvasa
```
