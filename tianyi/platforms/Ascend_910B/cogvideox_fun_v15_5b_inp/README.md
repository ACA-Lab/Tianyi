# CogVideoX-Fun V1.5 5B InP on Ascend 910B

[CogVideoX-Fun V1.5 5B](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-5b-InP) generates 53 frames at 672 × 384 and 8 fps. The full mask lets it generate from a prompt alone.

```bash
bash tianyi/platforms/Ascend_910B/cogvideox_fun_v15_5b_inp/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The mean over 16 [VBench](../../../../evaluation/vbench_t2v/) dimensions was **0.699025** on 15 prompts.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model cogvideox_fun_v15_5b_inp
```
