# CogVideoX Disney 4000 on Ascend 910B

The [Disney LoRA](https://huggingface.co/a-r-r-o-w/cogvideox-disney-adamw-4000-0.0003-constant) runs at scale 0.5 with [CogVideoX-5B](https://huggingface.co/zai-org/CogVideoX-5b). The script adds `BW_STYLE` to the prompt and generates 49 frames at 480 × 320 and 8 fps.

```bash
bash tianyi/platforms/Ascend_910B/cogvideox_disney_4000/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The mean over 16 [VBench](../../../../evaluation/vbench_t2v/) dimensions was **0.627890** on 15 prompts.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model cogvideox_disney_4000
```
