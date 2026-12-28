# Gf_style2 on Ascend 910B

The first run downloads [Gf_style2](https://huggingface.co/xiaolxl/Gf_style2).
The preset uses 768 × 768, 30 DPM++ SDE Karras steps and guidance 5.
The CPU generator and Brownian noise sampler share the request seed.

```sh
tianyi/platforms/Ascend_910B/gf_style2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Evaluate the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```sh
python3 -m evaluation.geneval.evaluate_ascend910b --model gf_style2
```
