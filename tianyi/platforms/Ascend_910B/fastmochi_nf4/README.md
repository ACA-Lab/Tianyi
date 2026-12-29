# FastMochi NF4 on Ascend 910B

The runner downloads [FastMochi](https://huggingface.co/FastVideo/FastMochi-diffusers/tree/92d7fc43102e9ba52d47d49fbab23e79a0d7fdfa), rounds the transformer weights to [NF4](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.45.5/csrc/kernels.cu) on CPU and runs the model in BF16. Each clip has 163 frames at 848 × 480 and 24 fps.

```sh
bash tianyi/platforms/Ascend_910B/fastmochi_nf4/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

Score the 15 [VBench T2V](../../../../evaluation/vbench_t2v/) clips on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model fastmochi_nf4
```
