# MOVA-360p

Animate one reference image and generate its audio track. The archived run
used one A100, BF16 and leaf-level CPU offload. The sampler produces 193
frames at 640 × 352 and 24 fps with 50 denoising steps. The shared CUDA 12.4
image supplies the author code, and Hugging Face supplies the checkpoint.

Example input · [input.jpg](input.jpg)

```bash
bash tianyi/models/mova_360p/run.sh \
    --image /workspace/tianyi/models/mova_360p/input.jpg --prompt "A brown bear in the water with a fish in its mouth." \
    --output outputs/mova.mp4
python3 -m evaluation.vbench_i2v.evaluate --model mova_360p
```

The archived run completed 15 of 15 samples. Its ten-dimension VBench I2V
mean was **0.8850598031921099**. The metric scores the generated video.

[Author code](https://github.com/OpenMOSS/MOVA/tree/1591b2557b42030a3421442c998dd6f5602ed9bd) · [Weights](https://huggingface.co/OpenMOSS-Team/MOVA-360p/tree/eab4aa91d6d5eb515e259a0c8533c90062b117a5) · [Evaluation](../../../evaluation/vbench_i2v/README.md)
