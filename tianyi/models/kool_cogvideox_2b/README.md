# KoolCogVideoX-2B

Generate 49 frames at 720 × 480 and 8 fps on one A100. The archived run used FLOAT16, 50 DDIM steps, guidance scale 6 and a seeded CUDA generator. The pipeline and its components run on CUDA, with VAE slicing and tiling. [Model release](https://huggingface.co/bertjiazheng/KoolCogVideoX-2b/tree/700b5285e7f4f9cb7c19a1a5ad9efb7806d8a4ed) · [Inference settings](config.json)

```sh
bash tianyi/models/kool_cogvideox_2b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/kool_cogvideox_2b/sample.mp4
```

Run the full 15-video evaluation from the repository root. All archived clips decoded successfully. The mean across the 16 VBench dimensions was **0.658795**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model kool_cogvideox_2b
```
