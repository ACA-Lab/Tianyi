# Motif-Video 2B Q5_K_M

Generate 121 frames at 1280 × 736 and 24 fps on one A100. The native pipeline uses 50 FlowMatch Euler steps, the configured guider and a seeded CUDA generator. The Q5_K_M transformer uses BF16 compute with model CPU offload. The shared components come from the matching Motif 2B snapshot. [Model](https://huggingface.co/Motif-Technologies/Motif-Video-2B-GGUF/tree/799559ab40833164e12a3f4c2b283d34765a082e) · [Pipeline components](https://huggingface.co/Motif-Technologies/Motif-Video-2B/tree/6748a1f5861a859aca13b30a0c65dd6f9942ca35) · [Sampling settings](config.json)

```sh
bash tianyi/models/motif_video_2b_q5_k_m/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/motif_video_2b_q5_k_m/swimming.mp4
```

Run `M001298-t2v-163` generated and decoded all 15 frozen videos (seeds 42–56). The unweighted mean of 16 VBench dimension scores was **0.561760**. [VBench T2V protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model motif_video_2b_q5_k_m
```
