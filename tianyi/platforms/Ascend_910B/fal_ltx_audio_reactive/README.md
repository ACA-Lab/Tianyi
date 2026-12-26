# LTX 2.3 Audio Reactive v2 on Ascend 910B

The runner downloads the [weights](https://huggingface.co/fal/ltx2.3-audio-reactive-lora) and reference beat, then generates 121 frames at 576 × 320 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/fal_ltx_audio_reactive/run.sh --image /workspace/tianyi/models/fal_ltx_audio_reactive/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/fal_ltx_audio_reactive/sample.mp4
```

Score 15 [VBench image and prompt pairs](../../../../evaluation/vbench_i2v/) across 10 dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model fal_ltx_audio_reactive
```
