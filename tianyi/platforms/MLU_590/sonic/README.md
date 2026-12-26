# Sonic on MLU590

Sonic animates a portrait from speech. It uses Whisper for audio features, SVD-XT for video generation and RIFE for frame interpolation. RIFE samples the image borders on CPU and returns the result to the MLU.

## Inference

The first run downloads [Sonic](https://huggingface.co/LeonJoe13/Sonic), [SVD-XT](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt) and [Whisper tiny](https://huggingface.co/openai/whisper-tiny). The default run uses 25 denoising steps and writes an MP4 with audio at 25 fps.

Example inputs · [portrait.jpg](../../../models/sonic/portrait.jpg) · [sample-speech.wav](../../../models/sonic/sample-speech.wav)

```sh
bash tianyi/platforms/MLU_590/sonic/run.sh \
  --image /workspace/tianyi/models/sonic/portrait.jpg \
  --audio /workspace/tianyi/models/sonic/sample-speech.wav --seed 42 \
  --output /outputs/sonic.mp4
```

## Evaluation

```sh
python3 evaluation/sonic_hdtf/evaluate_MLU590.py --model sonic
```

The evaluator prepares 100 four-second [HDTF](https://github.com/MRzzm/HDTF) clips and checks each first frame and audio track against the [fixed inputs](../../../../evaluation/sonic_hdtf/fixtures.json). SyncNet runs on the MLU and writes the mean Sync-C, Sync-D and absolute offset to `outputs/sonic_hdtf-mlu590/syncnet.json`. Use `--use-prepared` to reuse the same inputs when a source video is unavailable.

After matching the A100 matrix precision, the mean Sync-C was **5.227978** on MLU590 and **5.221703** on A100.
