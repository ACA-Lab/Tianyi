# HunyuanVideo I2V Q4_1

The workflow runs 20 steps at guidance 6 and produces 57 frames at 720 × 720 and 24 fps. The evaluation decoded the animated WebP and encoded its RGB frames in H.264. The archived ComfyUI process saw 4 A100 GPUs. [Checkpoint](https://huggingface.co/city96/HunyuanVideo-I2V-gguf/tree/820c6e6c020c06b8f257443be74437dde24b1fb6) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/hunyuan_video_i2v_q4_1/run.sh --image /workspace/tianyi/models/hunyuan_video_i2v_q4_1/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/hunyuan_video_i2v_q4_1/sample.mp4
```

The 15 videos from `M000361-i2v-05` decoded successfully. The mean over the 10 VBench dimensions was **0.782263**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model hunyuan_video_i2v_q4_1
```
