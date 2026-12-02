# LTX 2.3 FP8 Quants

Generate a clip on one A100.

```sh
bash tianyi/models/ltx23_quants/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_quants/sample.mp4
```

The archived workflow sampled 121 frames at 960 × 544 with 8 steps and CFG 1. It encodes the output at 24 fps. [Model release](https://huggingface.co/Hippotes/LTX-2.3-quants/tree/a33479850859ba43185520e6b05c36dee3f38dee) · [ComfyUI workflow](workflow.json)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx23_quants
```

All 15 archived videos decoded successfully. The mean across the 16 VBench dimensions was **0.559336**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)
