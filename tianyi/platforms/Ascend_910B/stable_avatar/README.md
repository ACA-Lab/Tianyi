# StableAvatar on Ascend 910B

Animate a portrait with [StableAvatar](https://huggingface.co/FrancisRing/StableAvatar)
and at least 3.4 seconds of speech.

```sh
tianyi/platforms/Ascend_910B/stable_avatar/run.sh \
  --image /workspace/tianyi/models/stable_avatar/portrait.jpg \
  --audio /workspace/tianyi/models/stable_avatar/sample-speech.wav \
  --prompt "A person speaking to the camera" --output /outputs/avatar.mp4
```

The 15 [VBench I2V](../../../../evaluation/vbench_i2v/) clips use the first
3.4 seconds of the [author's recording](https://github.com/Francis-Rings/StableAvatar/blob/38625187dc10913ba4facc32341a841ce0a8f29b/examples/case-1/audio.wav).
The ten-dimension mean was **0.763191** (A100 **0.761766**).

```sh
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model stable_avatar
```
