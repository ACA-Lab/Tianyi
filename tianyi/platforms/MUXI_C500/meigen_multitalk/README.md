# MeiGen MultiTalk on MetaX C500

[MultiTalk](https://github.com/MeiGen-AI/MultiTalk) animates a portrait from a caption and recorded speech. It generates 49 frames at 25 fps on one C500. The first run downloads [Wan 2.1 I2V 14B](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P), the [MultiTalk weights](https://huggingface.co/MeiGen-AI/MeiGen-MultiTalk) and [Wav2Vec2](https://huggingface.co/TencentGameMate/chinese-wav2vec2-base).

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example inputs · [portrait.jpg](../../../models/meigen_multitalk/portrait.jpg) · [sample-speech.wav](../../../models/meigen_multitalk/sample-speech.wav)

```sh
bash tianyi/platforms/MUXI_C500/meigen_multitalk/run.sh \
  --image /workspace/tianyi/models/meigen_multitalk/portrait.jpg \
  --audio /workspace/tianyi/models/meigen_multitalk/sample-speech.wav \
  --prompt 'A person speaking to the camera.' \
  --seed 42 --output /outputs/multitalk.mp4
```

The clip in `outputs/multitalk.mp4` uses the first 1.96 seconds of the recording.

## Evaluation

```sh
python3 -m evaluation.multitalk_hdtf.evaluate_MUXIC500 --model meigen_multitalk
```

The [HDTF evaluation](../../../../evaluation/multitalk_hdtf/README.md) measures lip sync on the same portrait and speech pair as A100.
