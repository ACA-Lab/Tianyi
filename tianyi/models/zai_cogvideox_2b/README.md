# Zai CogVideoX-2B

Generate 49 frames at 720 × 480 and 8 fps on one A100. The archived run used FLOAT16, 50 DDIM steps, guidance scale 6 and a seeded CUDA generator. The pipeline and its components run on CUDA, with VAE slicing and tiling. [Model release](https://huggingface.co/zai-org/CogVideoX-2b/tree/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01) · [Inference settings](config.json)

```sh
bash tianyi/models/zai_cogvideox_2b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/zai_cogvideox_2b/sample.mp4
```

Run the full 15-video evaluation from the repository root. All archived clips decoded successfully. The mean across the 16 VBench dimensions was **0.698462**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model zai_cogvideox_2b
```
