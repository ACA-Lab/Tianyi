# V-Express on MetaX C500

V-Express animates a reference portrait using speech and a sequence of
facial landmarks. The C500 runs the model in FP16 and uses the CPU for
InsightFace detection.

## Inference

Follow the [C500 setup](../README.md#setup). The inputs are a portrait, a mono 16 kHz WAV file and three 2D facial landmarks per frame. The launcher fetches the [V-Express weights](https://huggingface.co/tk93/V-Express), [VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse), [audio encoder](https://huggingface.co/facebook/wav2vec2-base-960h) and [InsightFace models](https://github.com/deepinsight/insightface/releases/tag/v0.7).

Example inputs · [portrait.jpg](../../../models/v_express/portrait.jpg) · [sample-speech.wav](../../../models/v_express/sample-speech.wav) · [portrait-keypoints.pth](../../../models/v_express/portrait-keypoints.pth)

```bash
tianyi/platforms/MUXI_C500/v_express/run.sh \
  --image /workspace/tianyi/models/v_express/portrait.jpg \
  --audio /workspace/tianyi/models/v_express/sample-speech.wav \
  --keypoints /workspace/tianyi/models/v_express/portrait-keypoints.pth --seed 42 \
  --output /outputs/portrait.mp4
```

## Evaluation

[AVSpeech](../../../../evaluation/v_express_avspeech/README.md) measures
reconstruction on 15 clips. The A100 and C500 runs use 25 steps, guidance
3.5 and 24-frame windows with four frames of overlap.

```bash
python3 -m evaluation.v_express_avspeech.evaluate_MUXIC500 --model v_express
```
