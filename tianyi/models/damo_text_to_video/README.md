# DAMO Text-to-Video 1.7B

The archived DAMO run used the 200-frame long-video configuration, VAE slicing, model CPU offload and a CUDA generator. The published weights match the archived components. The text encoder configuration has identical JSON values in both copies. Generate 200 frames at 576 × 320 and 4 fps. Sampling uses 25 steps and guidance 8.0 on one A100. [Publisher checkpoint](https://huggingface.co/ali-vilab/text-to-video-ms-1.7b/tree/8227dddca75a8561bf858d604cc5dae52b954d01)

```sh
bash tianyi/models/damo_text_to_video/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/damo_text_to_video/sample.mp4
```

All 15 videos from `M000442-t2v-08` decoded successfully. The mean across the 16 VBench dimensions was **0.405790**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model damo_text_to_video
```
