# TemporalDiff

TemporalDiff animates text prompts using its FP16 motion adapter and the pruned Stable Diffusion 1.5 EMA checkpoint. The one-A100 run sampled 16 frames at 512 × 512 and 8 fps with 30 DDIM steps, a linear beta schedule, linspace timesteps and guidance 7.5. [Motion weights](https://huggingface.co/CiaraRowles/TemporalDiff/tree/f48c5612d9be1e3867530310e9d5f3e2f38964cd) · [Base checkpoint](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14) · [Sampler and component versions](config.json)

```sh
bash tianyi/models/temporal_diff/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/temporal_diff/sample.mp4
```

Run `M000351-t2v-05` produced 15 decodable clips. Their 16-dimension VBench macro mean was **0.564712**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model temporal_diff
```
