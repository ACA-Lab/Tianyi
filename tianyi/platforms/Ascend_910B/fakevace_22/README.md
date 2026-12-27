# FakeVace2.2 on Ascend 910B

The runner downloads both [FakeVace checkpoints](https://huggingface.co/CCP6/FakeVace2.2) and the [Wan encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1) from Hugging Face. Each denoiser runs 20 Euler steps.

```bash
bash tianyi/platforms/Ascend_910B/fakevace_22/run.sh --prompt 'a car driving down a road' --seed 42 --output /outputs/sample.mp4
```

[VBench](../../../../evaluation/vbench_t2v/) scores 15 text-only prompts with 81 frames per clip.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model fakevace_22
```
