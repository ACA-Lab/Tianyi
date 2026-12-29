# KoolCogVideoX-2B on Ascend 910B

[KoolCogVideoX-2B](https://huggingface.co/bertjiazheng/KoolCogVideoX-2b/tree/700b5285e7f4f9cb7c19a1a5ad9efb7806d8a4ed) generates 49 frames at 720 × 480 and 8 fps. The [configuration](../../../models/kool_cogvideox_2b/config.json) uses 50 DDIM steps and a guidance scale of 6.

```bash
bash tianyi/platforms/Ascend_910B/kool_cogvideox_2b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The mean over 16 [VBench](../../../../evaluation/vbench_t2v/) dimensions was **0.684248** on 15 prompts.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model kool_cogvideox_2b
```
