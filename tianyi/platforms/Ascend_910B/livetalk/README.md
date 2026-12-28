# LiveTalk 1.3B on Ascend 910B

[LiveTalk](https://huggingface.co/GAIR/LiveTalk-1.3B-V0.1) animates a portrait
using five seconds of speech. Use a 16 kHz mono PCM16 WAV file.

```sh
tianyi/platforms/Ascend_910B/livetalk/run.sh \
  --image /workspace/tianyi/models/livetalk/portrait.jpg \
  --audio /workspace/tianyi/models/livetalk/sample-speech.wav \
  --prompt "A person speaks to the camera" --output /outputs/livetalk.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model livetalk
```

The 15 [VBench I2V](../../../../evaluation/vbench_i2v/) clips use the
[author's recording](https://github.com/GAIR-NLP/LiveTalk/blob/e0d555fc5edf8516fbed2c955f1c0f4b32476abb/examples/inference/example1.wav).
Each clip has 81 frames at 512 × 512 and 16 fps. The ten-dimension mean was
**0.725464** (A100 **0.724566**).
