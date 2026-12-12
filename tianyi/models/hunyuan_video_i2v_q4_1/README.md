# HunyuanVideo I2V Q4_1

The workflow runs 20 steps at guidance 6 and produces 57 frames at 720 × 720 and 24 fps. The evaluation decoded the animated WebP and encoded its RGB frames in H.264. ComfyUI disables TF32 for matrix multiplications and convolutions. [Checkpoint](https://huggingface.co/city96/HunyuanVideo-I2V-gguf/tree/820c6e6c020c06b8f257443be74437dde24b1fb6) · [Workflow](workflow.json)

```sh
GPU_ID=0 bash tianyi/models/hunyuan_video_i2v_q4_1/run.sh --image /outputs/reference.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/hunyuan_video_i2v_q4_1/sample.mp4
```

The 15-video run with TF32 disabled averaged **0.781409** across ten VBench I2V dimensions. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
GPU_ID=0 python3 evaluation/vbench_i2v/evaluate.py --model hunyuan_video_i2v_q4_1
```
