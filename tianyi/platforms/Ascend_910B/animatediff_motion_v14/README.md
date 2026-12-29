# AnimateDiff Motion Adapter v1.4 on Ascend 910B

The [v1.4 adapter](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-4) runs with [Realistic Vision V5.1](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE) and the [EMA VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema). The lossless RGB MP4 preserves the GIF palette and timing for all eight frames.

```bash
bash tianyi/platforms/Ascend_910B/animatediff_motion_v14/run.sh --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

The mean over 16 [VBench](../../../../evaluation/vbench_t2v/) dimensions was **0.635792** on 15 prompts.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model animatediff_motion_v14
```
