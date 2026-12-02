# LTX 2.3 CRT Animation

Generate a clip on one A100.

```sh
bash tianyi/models/ltx23_crt_animation/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_crt_animation/sample.mp4
```

The archived workflow sampled 33 frames at 576 × 320 with 8 steps and CFG 4. It encodes the output at 24 fps. The archived workflow prepends the literal text "crtanim,` (first token of every prompt)." to each benchmark prompt. [Model release](https://huggingface.co/lovis93/crt-animation-terminal-ltx-2.3-lora/tree/dae2a78b6bbda5b2bf69191df7093ac2583493c2) · [ComfyUI workflow](workflow.json)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx23_crt_animation
```

All 15 archived videos decoded successfully. The mean across the 16 VBench dimensions was **0.514528**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)
