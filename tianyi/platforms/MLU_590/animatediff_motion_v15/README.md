# AnimateDiff Motion Adapter v1.5 on MLU590

AnimateDiff v1.5 adds motion to Realistic Vision V5.1. This configuration uses the MSE VAE, 16 Euler Ancestral steps and guidance 7.5 to generate 16 frames at 384 × 384 and 10 fps. The runtime moves whole components onto the card for FP16 inference and returns them to host memory between stages. The launcher downloads the pinned base, VAE and [motion adapter](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-5/tree/35dbf62fc976b40acaaf51192d24c1303cfe2dfb).

```sh
bash tianyi/platforms/MLU_590/animatediff_motion_v15/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animatediff_v15.mp4
```

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model animatediff_motion_v15
```

Evaluation uses the 15 frozen prompts and 16 dimensions of the shared [VBench T2V protocol](../../../../evaluation/vbench_t2v/README.md).
