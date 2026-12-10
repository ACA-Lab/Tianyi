# WindowSeat

Remove image reflections with the original WindowSeat inference on two A100 devices. The loader downloads the Qwen-Image-Edit-2509 VAE and transformer, WindowSeat LoRA and fixed text embeddings. [WindowSeat weights](https://huggingface.co/huawei-bayerlab/windowseat-reflection-removal-v1-0/tree/c1f59ca02bff68535c976e5e17147b3d9323309e)

Example input · [reflections](reflections/)

```sh
GPU_ID=0,1 bash tianyi/models/windowseat/run.sh --input /workspace/tianyi/models/windowseat/reflections --output /outputs/windowseat
```

```sh
GPU_ID=0,1 python3 evaluation/windowseat/evaluate.py
```

The benchmark runs the authors' Nature, Real20 and SIR2-500 evaluation on 540 paired images. It uses BF16, 768-pixel short-edge tiles, batch size 2 and seed 42. The archived SIR2-500 weighted result was **25.76862 dB PSNR**, **0.913806 SSIM**, **0.961112 MS-SSIM** and **0.065835 LPIPS**. [Official evaluation](https://github.com/huawei-bayerlab/windowseat-reflection-removal/tree/e5ccbebd583ba53f385092ff5cb02898f1645709)
