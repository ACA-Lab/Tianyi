# JoyHallo-v1 on MLU590

[JoyHallo](https://github.com/jdh-algo/JoyHallo) animates a portrait from Mandarin speech. The MLU runs the video model and VAE in FP16. Face detection, vocal separation and speech encoding run on the CPU.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MLU590). The first run downloads the [checkpoint](https://huggingface.co/jdh-algo/JoyHallo-v1) and its audio and face models from Hugging Face.

The seed-42 noise stream uses the shared A100 tables. If the cache is empty, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and copy `$HF_HOME/tianyi/a100-sincos` to the same location on the MLU host.

Example inputs · [portrait.jpg](../../../models/joyhallo_v1/portrait.jpg) · [mandarin-speech.wav](../../../models/joyhallo_v1/mandarin-speech.wav)

```bash
bash tianyi/platforms/MLU_590/joyhallo_v1/run.sh \
  --image /workspace/tianyi/models/joyhallo_v1/portrait.jpg \
  --audio /workspace/tianyi/models/joyhallo_v1/mandarin-speech.wav \
  --output /outputs/talking.mp4
```

## Evaluation

The evaluator downloads the author's `1.jpg` and `0.wav` and renders 422 frames at 512 × 512 and 25 fps. Each 16-frame clip uses two frames of history, 40 DDIM steps and guidance 3.5. The same CPU SyncNet scorer as on A100 writes the confidence and offset to `outputs/joyhallo_v1/metrics.json`.

```bash
python3 evaluation/joyhallo_syncnet/evaluate_MLU590.py --model joyhallo_v1
```
