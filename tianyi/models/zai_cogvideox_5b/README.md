# Zai CogVideoX-5B

Generate 49 frames at 720 × 480 and 8 fps on one A100. The archived run used BFLOAT16, 50 DDIM steps, guidance scale 6 and a seeded CUDA generator. The pipeline uses model CPU offload and VAE tiling. [Model release](https://huggingface.co/zai-org/CogVideoX-5b/tree/8fc5b281006c82b82d34fd2543d2f0ebb4e7e321) · [Inference settings](config.json)

```sh
bash tianyi/models/zai_cogvideox_5b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/zai_cogvideox_5b/sample.mp4
```

Run the full 15-video evaluation from the repository root. All archived clips decoded successfully. The mean across the 16 VBench dimensions was **0.638845**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model zai_cogvideox_5b
```
