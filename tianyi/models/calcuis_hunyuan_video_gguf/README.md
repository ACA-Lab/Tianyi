# Calcuis HunyuanVideo GGUF

The workflow runs 20 steps at guidance 6 and produces 73 frames at 512 × 512 and 24 fps. The evaluation decoded the animated WebP and encoded its RGB frames in H.264. The sampler saw one A100. [Checkpoint](https://huggingface.co/calcuis/hunyuan-gguf/tree/b7a7788d903c6b48265adc6f826e952b822c06ac) · [Workflow](workflow.json)

```sh
bash tianyi/models/calcuis_hunyuan_video_gguf/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/calcuis_hunyuan_video_gguf/sample.mp4
```

The 15 videos from `M000313-t2v-08` decoded successfully. The mean over the 16 VBench dimensions was **0.660899**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model calcuis_hunyuan_video_gguf
```
