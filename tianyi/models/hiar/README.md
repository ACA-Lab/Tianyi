# HiAR

The A100 run used the original timestep-first sampler with EMA weights. It generated 81 frames at 832 × 480 and 16 fps from 21 latent frames. [HiAR checkpoint](https://huggingface.co/jackyhate/HiAR/tree/f3f141d74e1a55f3e8c695118bd969b15cedf59a) · [Wan 2.1 components](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a) · [Sampling settings](config.json)

```bash
bash tianyi/models/hiar/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/hiar.mp4
python3 evaluation/vbench_t2v/evaluate.py --model hiar
```

The archived 15-video VBench score is **0.682091**, the mean of 16 dimensions.
