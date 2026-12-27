# OpenVid STDiT on Ascend 910B

Generate 16 frames at 512 × 512 and 8 fps. The first run downloads [STDiT](https://huggingface.co/nkp37/OpenVid-1M/tree/93a4247a6f7c9e6b21b24f7b2950ac4c8fc33bda/model_weights), the [VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema) and [T5-XXL](https://huggingface.co/google/t5-v1_1-xxl). T5 uses FP32 on the CPU and needs about 45 GB of host memory for its weights.

```bash
tianyi/platforms/Ascend_910B/openvid_stdit/run.sh \
    --prompt "a person swimming in ocean" --output /outputs/openvid.mp4
```

The [15-prompt VBench evaluation](../../../../evaluation/vbench_t2v/) averaged **0.736758** across 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model openvid_stdit
```
