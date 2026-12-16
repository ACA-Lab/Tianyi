# MiniSora DMLab on MLU590

MiniSora generates short DeepMind Lab scenes from noise. The transformer predicts RGB frames directly. Choose a seed to sample a scene. The model takes no text prompt.

The shared MLU590 image includes the [MiniSora pipeline](https://github.com/YN35/minisora/tree/b56d52ccbc3c54a825cd9b5b947b1098e2efb0f3). The first run downloads the [checkpoint](https://huggingface.co/ramu0e/minisora-dmlab/tree/455228516f3ffa6c278c4334fd711961b5b2c2a0) from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/minisora_dmlab/run.sh --seed 42 --output /outputs/minisora_dmlab/sample.mp4
```

Each clip contains 20 frames at 64 × 64 and 25/3 fps. Both platforms use FP16, FlashAttention 2 and 28 FlowMatch Euler steps.

[VBench](../../../../evaluation/vbench_t2v/README.md) uses seeds 42 through 56. The prompts label the 15 clips for scoring only. The mean across 16 dimensions was **0.262892** on MLU590 and **0.261774** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model minisora_dmlab
```
