# LiveTalk 1.3B on MLU590

[LiveTalk](https://github.com/GAIR-NLP/LiveTalk/tree/e0d555fc5edf8516fbed2c955f1c0f4b32476abb) animates a portrait from speech and a text prompt. The single-card pipeline runs in BF16 with four denoising steps per block. It produces 81 frames at 512 × 512 and 16 fps. The MP4 contains the video stream only.

## Inference

The first run downloads the [LiveTalk, Wan 2.1 and Wav2Vec2 checkpoints](../../../models/livetalk/config.json) from Hugging Face. Use `--author-audio` in place of `--audio` to try the five-second example from the authors.

Example inputs · [portrait.jpg](../../../models/livetalk/portrait.jpg) · [sample-speech.wav](../../../models/livetalk/sample-speech.wav)

```bash
bash tianyi/platforms/MLU_590/livetalk/run.sh \
  --image /workspace/tianyi/models/livetalk/portrait.jpg \
  --audio /workspace/tianyi/models/livetalk/sample-speech.wav \
  --prompt 'A person speaks to the camera' \
  --output /outputs/avatar.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses the same author audio for all 15 image and prompt pairs. The mean over ten video metrics was **0.725430** on MLU590 and **0.724566** on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model livetalk
```

The upstream code is licensed under CC BY-NC-SA 4.0.
