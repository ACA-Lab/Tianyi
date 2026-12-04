# SANA-Video 2B 720p Native

The A100 run used the native SANA checkpoint with the LTX-2 VAE and resolution binning disabled. It generated 81 frames at 1280 × 704 and 16 fps. [Checkpoint](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_720p/tree/dee6b63d48ebbc47682b30fcb3fb6525ea0018a6) · [LTX-2 VAE](https://huggingface.co/Lightricks/LTX-2/tree/64f65d09e0b76c96202b5bc09997673184cf9b5d/vae) · [Sampling settings](config.json)

```bash
bash tianyi/models/sana_video_2b_720p_native/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sana-video-720p.mp4
python3 evaluation/vbench_t2v/evaluate.py --model sana_video_2b_720p_native
```

The archived 15-video VBench score is **0.756304**, the mean of 16 dimensions.
