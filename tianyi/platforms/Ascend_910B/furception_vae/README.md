# Furception VAE on Ascend 910B

The runner downloads [Furception VAE](https://huggingface.co/RedRocket/furception_vae) and decodes the posterior mode in FP32. Place `input.png` in `outputs/`.

```bash
bash tianyi/platforms/Ascend_910B/furception_vae/run.sh --image /outputs/input.png --output /outputs/furception_vae.png
```

Measure RGB PSNR and SSIM on the [Set14 center crops](../../../../evaluation/set14_vae/).

```bash
python3 -m evaluation.set14_vae.evaluate_ascend910b --model furception_vae
```
