# CogVideoX1.5-5B

Generate 81 frames at 1360 × 768 and 8 fps on one A100. The archived run used BFLOAT16, 50 DDIM steps, guidance scale 6 and a seeded CUDA generator. The pipeline uses sequential CPU offload and VAE slicing and tiling. [Model release](https://huggingface.co/zai-org/CogVideoX1.5-5B/tree/fdc5267c90b5c06492985b966e43aae984e189e0) · [Inference settings](config.json)

```sh
bash tianyi/models/zai_cogvideox_15_5b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/zai_cogvideox_15_5b/sample.mp4
```

Run the full 15-video evaluation from the repository root. All archived clips decoded successfully. The mean across the 16 VBench dimensions was **0.566706**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model zai_cogvideox_15_5b
```
