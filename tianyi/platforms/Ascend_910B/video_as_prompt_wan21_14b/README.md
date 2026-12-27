# Video-As-Prompt Wan2.1-14B on Ascend 910B

The runner downloads the [weights](https://huggingface.co/ByteDance/Video-As-Prompt-Wan2.1-14B) and the [motion reference](https://github.com/bytedance/Video-As-Prompt/blob/0f30aedfc09c698d9b2ffc0d70d608a7f22d8403/assets/videos/demo/man-534.mp4). It samples 49 frames from the reference and writes an 832×480 clip at 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/video_as_prompt_wan21_14b/run.sh \
  --image /workspace/tianyi/models/video_as_prompt_wan21_14b/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/sample.mp4
```

Evaluate the 15 [VBench-I2V](../../../../evaluation/vbench_i2v/) image and prompt pairs.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model video_as_prompt_wan21_14b
```
