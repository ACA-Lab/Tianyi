# SANA-Video 2B 480p on Ascend 910B

The runner downloads [SANA-Video 2B 480p](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_480p_diffusers) and generates 81 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/sana_video_2b_480p/run.sh --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

Score the 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model sana_video_2b_480p
```
