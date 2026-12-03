# Motif-Video 2B

Generate 121 frames at 1280 × 736 and 24 fps on one A100. The native pipeline uses 50 FlowMatch Euler steps, the configured guider and a seeded CUDA generator. The native BF16 pipeline stays on the GPU. [Model](https://huggingface.co/Motif-Technologies/Motif-Video-2B/tree/6748a1f5861a859aca13b30a0c65dd6f9942ca35) · [Sampling settings](config.json)

```sh
bash tianyi/models/motif_video_2b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/motif_video_2b/swimming.mp4
```

Run `M001297-t2v-10` generated and decoded all 15 frozen videos (seeds 42–56). The unweighted mean of 16 VBench dimension scores was **0.587490**. [VBench T2V protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model motif_video_2b
```
