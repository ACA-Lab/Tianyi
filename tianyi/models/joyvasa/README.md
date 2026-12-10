# JoyVASA

Animate a portrait using speech on one A100. The human mode uses LivePortrait
and the animal mode adds the authors' XPose landmark detector. The launcher
downloads the pinned JoyVASA, LivePortrait and Chinese HuBERT weights.

Example inputs · [portrait.jpg](portrait.jpg) · [sample-speech.wav](sample-speech.wav)

```bash
bash tianyi/models/joyvasa/run.sh --image /workspace/tianyi/models/joyvasa/portrait.jpg \
    --audio /workspace/tianyi/models/joyvasa/sample-speech.wav --animation-mode human --output outputs/avatar.mp4
python3 -m evaluation.vbench_i2v.evaluate --model joyvasa
```

The archived VBench I2V evaluation used 15 reference images and one shared
author speech clip. Five fixtures ran in animal mode and ten ran in human
mode. The model receives the image, audio and seed. The evaluator uses the
original VBench annotations. The 321-frame clips include their audio tracks.
The ten-dimension mean was **0.739025**.

[Author code and example audio](https://github.com/jdh-algo/JoyVASA/tree/916a90f8de490e8648fee460c1200bd5d9a795af) · [Weights](https://huggingface.co/jdh-algo/JoyVASA/tree/b8f13fe9c23679c56f21b1baafb92ed00dc087c3) · [Evaluation](../../../evaluation/vbench_i2v/README.md)
