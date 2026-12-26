# LiveTalk 1.3B on MetaX C500

LiveTalk animates a portrait from a reference image, speech audio and a
prompt. The shared A100 and C500 route uses BF16 and four denoising steps per
causal block. It writes an 81-frame 512 × 512 MP4 at 16 fps.

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card's render node. The launcher loads the pinned
[LiveTalk weights](https://huggingface.co/GAIR/LiveTalk-1.3B-V0.1/tree/be14ffdf356e73e328db88595ccf62e7e1374b74),
Wan2.1 and Wav2Vec2 files from Hugging Face.

Example inputs · [portrait.jpg](../../../models/livetalk/portrait.jpg) · [sample-speech.wav](../../../models/livetalk/sample-speech.wav)

```bash
tianyi/platforms/MUXI_C500/livetalk/run.sh \
  --image /workspace/tianyi/models/livetalk/portrait.jpg \
  --audio /workspace/tianyi/models/livetalk/sample-speech.wav \
  --prompt 'A person speaks to the camera' \
  --seed 42 --output /outputs/livetalk.mp4
```

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)
uses 15 image–prompt pairs and the same five-second author audio for each
pair.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model livetalk
```
