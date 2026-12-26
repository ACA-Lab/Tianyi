# AnimeGen T2V on MLU590

AnimeGen generates anime video with separate high- and low-noise denoisers and their matching Lightning adapters at weights 2.0 and 1.0. Both platforms use FP8 weight storage, BF16 denoising and an FP32 VAE. Eight FlowMatch Euler steps at shift 3.0 and guidance 1.0 produce 81 frames at 832 × 480. The shared MLU590 image downloads the pinned checkpoints and adapters from Hugging Face. [Checkpoint and settings](../../../models/animegen_t2v/config.json)

```sh
bash tianyi/platforms/MLU_590/animegen_t2v/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animegen_t2v/sample.mp4
```

Both entries round RGB pixels before encoding H.264 at 16 fps. The 15-prompt VBench run scored **0.678023** on MLU590 and **0.712843** on A100 across 16 dimensions. [VBench T2V protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model animegen_t2v
```
