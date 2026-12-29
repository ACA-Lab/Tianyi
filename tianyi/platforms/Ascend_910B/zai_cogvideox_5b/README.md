# CogVideoX-5B on Ascend 910B

[CogVideoX-5B](https://huggingface.co/zai-org/CogVideoX-5b) generates 49 frames at 720 × 480 and 8 fps. The [configuration](../../../models/zai_cogvideox_5b/config.json) uses BF16, model CPU offload, VAE tiling and 50 DDIM steps with guidance 6.

```bash
bash tianyi/platforms/Ascend_910B/zai_cogvideox_5b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The mean over 16 [VBench](../../../../evaluation/vbench_t2v/) dimensions was **0.631349** on 15 prompts.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model zai_cogvideox_5b
```
