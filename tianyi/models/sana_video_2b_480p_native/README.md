# SANA-Video 2B 480p Native

The A100 run used the original SANA checkpoint and Wan VAE to generate 81 frames at 832 × 480 and 16 fps. The pinned release contains the same checkpoint and VAE bytes as the archived run. [Model files](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_480p/tree/7dd4f2fcddc7db57597238d728e1f430129827ff) · [Sampling settings](config.json)

```bash
bash tianyi/models/sana_video_2b_480p_native/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sana-video-480p.mp4
python3 evaluation/vbench_t2v/evaluate.py --model sana_video_2b_480p_native
```

The archived 15-video VBench score is **0.759864**, the mean of 16 dimensions.
