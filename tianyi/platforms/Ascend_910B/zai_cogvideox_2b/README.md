# CogVideoX-2B on Ascend 910B

[CogVideoX-2B](https://huggingface.co/zai-org/CogVideoX-2b) generates 49 frames at 720 × 480 and 8 fps. The [configuration](../../../models/zai_cogvideox_2b/config.json) uses 50 DDIM steps and a guidance scale of 6.

```bash
bash tianyi/platforms/Ascend_910B/zai_cogvideox_2b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The mean over 16 [VBench](../../../../evaluation/vbench_t2v/) dimensions was **0.688942** on 15 prompts.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model zai_cogvideox_2b
```
