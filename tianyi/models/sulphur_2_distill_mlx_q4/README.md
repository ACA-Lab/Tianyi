# Sulphur 2 Distilled MLX Q4

The first run converts the MLX transformer and connector to two CUDA-loadable BF16 files in the Hugging Face cache (44.3 GB combined). The workflow generates video and audio in eight Euler ancestral CFG++ steps, upscales the video latent by 2× and refines it with three LCM steps. [MLX checkpoint](https://huggingface.co/MLXBits/sulphur-2-distill-mlx-q4/tree/d210a0937cac3464ef80c74806e886beddf19a8e) · [Video and audio VAEs](https://huggingface.co/vantagewithai/Sulphur-2-Base-Split/tree/fc1c776c35900659a4c364e7c97734460a36997b)

```sh
bash tianyi/models/sulphur_2_distill_mlx_q4/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sulphur_2_distill_mlx_q4/sample.mp4
```

A100 run `M001291-sulphur-mlxq4-b1-t2v15-20261127` generated 15 clips on one GPU using seeds 42–56 in both sampling stages. This short-clip VBench proxy used one replicate per prompt and 49 frames at 1024 × 576 and 24 fps. All clips decoded. The mean across the 16 dimensions was **0.661924275901452**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model sulphur_2_distill_mlx_q4
```
