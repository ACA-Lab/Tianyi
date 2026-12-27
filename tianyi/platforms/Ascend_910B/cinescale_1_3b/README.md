# CineScale 1.3B on Ascend 910B

The runner downloads [Wan2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) and the [CineScale LoRA](https://huggingface.co/Eyeline-Labs/CineScale). Each clip has 17 frames at 1920 × 1088 and 15 fps.

```sh
bash tianyi/platforms/Ascend_910B/cinescale_1_3b/run.sh --prompt 'a person swimming in ocean' --seed 42
```

Run the same 15-prompt [VBench proxy](../../../../evaluation/vbench_t2v/) as A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model cinescale_1_3b
```
