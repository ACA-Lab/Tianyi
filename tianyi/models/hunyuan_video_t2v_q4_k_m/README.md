# HunyuanVideo T2V Q4_K_M

The workflow runs 50 steps at guidance 6 and produces 49 frames at 1280 × 720 and 16 fps. The evaluation decoded the animated WebP and encoded its RGB frames in H.264. The sampler saw one A100. [Checkpoint](https://huggingface.co/city96/HunyuanVideo-gguf/tree/6869e07d25cffdff09f7c10a79887ac24217b67b) · [Workflow](workflow.json)

```sh
bash tianyi/models/hunyuan_video_t2v_q4_k_m/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/hunyuan_video_t2v_q4_k_m/sample.mp4
```

The 15 videos from `M000360-t2v-04` decoded successfully. The mean over the 16 VBench dimensions was **0.618840**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model hunyuan_video_t2v_q4_k_m
```
