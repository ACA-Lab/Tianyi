# KDTalker on MetaX C500

[KDTalker](https://github.com/chaolongy/KDTalker) animates a portrait
from a speech recording. The runner reuses the [A100 checkpoint loader](../../../models/kdtalker/infer.py)
to download the [published weights](https://huggingface.co/ChaolongYang/KDTalker).
The upstream code is licensed for research under CC BY-NC 4.0.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node.

Example inputs · [portrait.jpg](../../../models/kdtalker/portrait.jpg) · [sample-speech.wav](../../../models/kdtalker/sample-speech.wav)

```sh
bash tianyi/platforms/MUXI_C500/kdtalker/run.sh \
  --portrait /workspace/tianyi/models/kdtalker/portrait.jpg \
  --audio /workspace/tianyi/models/kdtalker/sample-speech.wav \
  --output /outputs/generated.mp4
```

KDTalker runs 50 DDIM steps per chunk with seed 42. It renders
512 × 512 frames at 25 fps and attaches the audio to the MP4.

## Evaluation

The [VBench evaluation](../../../../evaluation/kdtalker_vbench/README.md)
uses the synthetic id0888 portrait and eight seconds of LibriSpeech audio.
It scores the resulting 200 frames on CPU across nine visual dimensions.

```sh
python3 -m evaluation.kdtalker_vbench.evaluate_MUXIC500
```
