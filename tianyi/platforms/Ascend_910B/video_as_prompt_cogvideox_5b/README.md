# Video-As-Prompt CogVideoX-5B on Ascend 910B

The first run downloads the [weights](https://huggingface.co/ByteDance/Video-As-Prompt-CogVideoX-5B/tree/437f6f90d2d506e32a62389e7dbcd3d02b9de5e5) and [motion reference](https://github.com/bytedance/Video-As-Prompt/blob/0f30aedfc09c698d9b2ffc0d70d608a7f22d8403/assets/videos/demo/object-725.mp4). The output is a 49-frame video at 720 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/video_as_prompt_cogvideox_5b/run.sh \
    --image /workspace/tianyi/models/video_as_prompt_cogvideox_5b/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

On 15 [VBench-I2V](../../../../evaluation/vbench_i2v/) clips, the mean across ten dimensions was **0.8218** on 910B and **0.8401** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model video_as_prompt_cogvideox_5b
```
