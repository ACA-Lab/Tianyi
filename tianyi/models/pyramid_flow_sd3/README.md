# Pyramid-Flow SD3

Generate 121 frames at 640 × 384 and 24 fps with the BF16 384p model. The VAE, transformer and text encoders stay on one A100. The recorded sampler projected each four-element Gaussian draw onto the zero-mean subspace for the block covariance at γ = 1/3. [Weights](https://huggingface.co/rain1011/pyramid-flow-sd3/tree/a47c8ee2cbeda5813be9bc2bf67bc52ee6698ab3) · [Pyramid-Flow](https://github.com/jy0205/Pyramid-Flow)

```sh
bash tianyi/models/pyramid_flow_sd3/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/pyramid_flow_sd3.mp4
```

VBench scored all 15 videos across 16 dimensions. The archived mean was **0.705534**. [VBench protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model pyramid_flow_sd3
```
