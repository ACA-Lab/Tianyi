# SkyReels V3 A2V on MetaX C500

[SkyReels V3 A2V](https://github.com/SkyworkAI/SkyReels-V3) animates a
portrait using speech and a text prompt. The runner downloads the
[19B checkpoint](https://huggingface.co/Skywork/SkyReels-V3-A2V-19B)
and uses the [A100 sampling settings](../../../models/skyreels_v3_a2v/config.json).
The transformer uses BF16 computation, FP8 weights and CPU offload.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to your render node.

Example inputs · [portrait.jpg](../../../models/skyreels_v3_a2v/portrait.jpg) · [sample-speech.wav](../../../models/skyreels_v3_a2v/sample-speech.wav)

```sh
bash tianyi/platforms/MUXI_C500/skyreels_v3_a2v/run.sh \
  --image /workspace/tianyi/models/skyreels_v3_a2v/portrait.jpg \
  --audio /workspace/tianyi/models/skyreels_v3_a2v/sample-speech.wav \
  --prompt 'A person is giving a speech.' \
  --seed 42 --output /outputs/speaker.mp4
```

The model runs four steps with shift 11 and text and audio guidance 1.
The pipeline uses an internal length of 81 frames and writes 45 frames
at 25 fps for the example duration.

## Evaluation

[SyncNet](../../../../evaluation/skyreels_v3_syncnet/README.md) compares
mouth motion with the audio in each of 15 generated clips. The evaluator
downloads the synthetic portrait and LibriSpeech recordings.

```sh
python3 -m evaluation.skyreels_v3_syncnet.evaluate_MUXIC500
```
