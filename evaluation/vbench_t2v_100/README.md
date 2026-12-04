# Zeroscope XL VBench evaluation

```sh
python3 evaluation/vbench_t2v_100/evaluate.py
```

The [VBench prompt suite](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench/VBench_full_info.json) contains 944 distinct prompts. The archived run sampled 100 without replacement with Python seed 42, sorted the chosen prompts, and used inference seeds 42–141. The subset is frozen in [prompts.json](prompts.json).

VBench scores both 50-clip groups of final XL outputs with its seven custom-input judges. The primary metric is overall consistency, which compares each video with its prompt using ViCLIP. The evaluation reports the mean per-video value for each dimension, including the raw 0–100 MUSIQ scale for imaging quality. The published evaluator uses the archived VBench source revision in the CUDA 11.7 scoring image. The archived A100 score was produced with CUDA 12.4.
