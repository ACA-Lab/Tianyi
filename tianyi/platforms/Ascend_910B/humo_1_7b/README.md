# HuMo 1.7B on Ascend 910B

The runner downloads [HuMo](https://huggingface.co/bytedance-research/HuMo), [Wan2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) and [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3). It uses the author's `audio1.wav` by default. Pass `--audio` to supply a different recording.

```bash
bash tianyi/platforms/Ascend_910B/humo_1_7b/run.sh \
  --image /workspace/tianyi/models/humo_1_7b/input.jpg \
  --prompt 'A person looks toward the camera.' --seed 42 --output /outputs/sample.mp4
```

[VBench-I2V](../../../../evaluation/vbench_i2v/) uses the same audio for all 15 clips and scores all 97 frames at 25 fps.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model humo_1_7b
```
