# Animov 0.1.1 on MLU590

Animov 0.1.1 generates eight 256 × 256 animation frames at 8 fps. The FP16 checkpoint runs on one MLU590 with its original DDIM scheduler, 15 steps and guidance 7.5. The first run downloads the model from Hugging Face. [Checkpoint](https://huggingface.co/strangeman3107/animov-0.1.1/tree/8476fba4d1f3a35645e8800394da44164f4a769e) · [Sampling settings](../../../models/animov_0_1_1/config.json)

```sh
bash tianyi/platforms/MLU_590/animov_0_1_1/run.sh --prompt 'a skateboarder rolls down a street' --seed 42 --output /outputs/animov_0_1_1/sample.mp4
```

VBench scores 15 clips across 16 dimensions on CPU. The archived mean was **0.616350** on MLU590 and **0.644666** on A100. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model animov_0_1_1
```
