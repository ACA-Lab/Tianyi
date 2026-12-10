# Furception VAE

Reconstruct an RGB image with the [Furception checkpoint](https://huggingface.co/RedRocket/furception_vae). The VAE encodes to the posterior mode and decodes in FP32 on one A100. Input width and height must be multiples of eight.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/furception_vae/run.sh --image /workspace/tianyi/models/furception_vae/castle.jpg --output /outputs/reconstruction.png
python3 evaluation/set14_vae/evaluate.py --model furception_vae
```

The [Set14 evaluation](../../../evaluation/set14_vae/) measured **25.923914 dB PSNR** and **0.738783 SSIM** across 14 crops.
