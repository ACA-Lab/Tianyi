# AnimateDiff Motion Adapter v1.5-3 on Ascend 910B

The [v1.5-3 adapter](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-5-3) uses [Realistic Vision V5.1](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE) and the [MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse). It generates 16 frames at 384 × 384 and 10 fps in 25 Euler ancestral steps.

```bash
bash tianyi/platforms/Ascend_910B/animatediff_motion_v15_3/run.sh --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

The mean over 16 [VBench](../../../../evaluation/vbench_t2v/) dimensions was **0.647553** on 15 prompts.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model animatediff_motion_v15_3
```
