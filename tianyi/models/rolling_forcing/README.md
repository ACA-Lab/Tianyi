# RollingForcing

The archived A100 run used the five-step BF16 DMD sampler with regular generator weights and Wan 2.1 1.3B components. It produced 81 frames at 832 × 480 and 16 fps on one GPU. Tencent licenses RollingForcing for academic use. [Author code and license](https://github.com/TencentARC/RollingForcing/tree/a1477d09e85dc759a6a6728f55f77f59342ce388) · [Checkpoint](https://huggingface.co/TencentARC/RollingForcing/tree/20edee70781b8586d03f9a9a42b613f8fa8f556a) · [Sampling and download configuration](config.json)

```bash
bash tianyi/models/rolling_forcing/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/rolling-forcing.mp4
python3 evaluation/vbench_t2v/evaluate.py --model rolling_forcing
```

The archived 15-video VBench score is **0.689741**, the mean of 16 dimensions.
