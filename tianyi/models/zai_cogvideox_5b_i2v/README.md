# Zai CogVideoX-5B I2V

Generate 49 frames at 720 × 480 and 8 fps on one A100. The archived run used BFLOAT16, 50 DDIM steps, guidance scale 6 and a seeded CUDA generator. The pipeline uses model CPU offload, VAE slicing and tiling. It receives each original RGB image at its source resolution. [Model release](https://huggingface.co/zai-org/CogVideoX-5b-I2V/tree/a6f0f4858a8395e7429d82493864ce92bf73af11) · [Inference settings](config.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/zai_cogvideox_5b_i2v/run.sh --image /workspace/tianyi/models/zai_cogvideox_5b_i2v/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/zai_cogvideox_5b_i2v/sample.mp4
```

Run the full 15-video evaluation from the repository root. All archived clips decoded successfully. The mean across the 10 VBench dimensions was **0.8685817960260603**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model zai_cogvideox_5b_i2v
```
