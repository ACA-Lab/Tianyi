# Stable Zero123

Generate novel views from an image and a relative camera position using the native threestudio DDIM sampler. The archived runs used the research checkpoint with 50 steps, guidance 3 and eta 0. [Model and research license](https://huggingface.co/stabilityai/stable-zero123) · [GSO protocol](../../../evaluation/gso_zero123/)

Example input · [mug.png](mug.png)

```sh
bash scripts/run_a100.sh a100-cu124-stable-zero123 python -m tianyi.models.stable_zero123.infer --image /workspace/tianyi/models/stable_zero123/mug.png --azimuth 90 --output /outputs/stable_zero123.png
```

The archived nominal-angle scores were **10.152290253881654 dB** PSNR and **0.402410321797972** global SSIM. With the per-view calibrated camera parameters they were **13.06277101248478 dB** and **0.54644311362693**.

```sh
bash scripts/run_a100.sh a100-cu124-stable-zero123 python -m evaluation.gso_zero123.evaluate --model stable_zero123
bash scripts/run_a100.sh a100-cu124-stable-zero123 python -m evaluation.gso_zero123.evaluate --model stable_zero123 --calibrated --output-dir /outputs/gso_stable_zero123_calibrated
```
