# Wan2.1 Native T2V 1.3B

The native Wan sampler runs 50 UniPC steps with shift 8, guidance 6.0 and model offload. The author’s BF16 1.3B model and UMT5 encoder generate 81 frames at 832 × 480. The author’s video writer maps the output from [−1, 1] to RGB at 16 fps. [Author checkpoint](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a)

```sh
bash tianyi/models/wan21_native_t2v_1_3b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_native_t2v_1_3b/sample.mp4
```

All 15 videos from `M002197-t2v-23` decoded at 16 fps on one A100. The mean over the 16 VBench dimensions was **0.710797**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_native_t2v_1_3b
```
