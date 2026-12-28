# SANA-Video 2B 480p Native on Ascend 910B

The native sampler downloads the [SANA checkpoint and Wan VAE](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_480p) and [Gemma 2 2B](https://huggingface.co/Efficient-Large-Model/gemma-2-2b-it). It generates 81 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/sana_video_2b_480p_native/run.sh --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

Score all 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model sana_video_2b_480p_native
```
