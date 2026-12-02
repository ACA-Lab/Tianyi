# Zeroscope v2 576w

The A100 run sampled 24 frames at 576 × 320 in 40 steps and encoded them at 8 fps. It uses DPM-Solver multistep with VAE slicing and a CUDA generator. [Model release](https://huggingface.co/cerspense/zeroscope_v2_576w/tree/6963642a64dbefa93663d1ecebb4ceda2d9ecb28)

```sh
bash tianyi/models/zeroscope_v2_576w/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/zeroscope_v2_576w/sample.mp4
```

Run the 15-prompt evaluation from the repository root. The archived mean across the 16 VBench dimensions is **0.636595**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model zeroscope_v2_576w
```
