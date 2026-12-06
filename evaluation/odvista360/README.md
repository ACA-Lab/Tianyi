# ODVista360 test/HR

The archived 3K run used all 20 test videos. Each trajectory generates 27 frames at 8 fps using seed `42 + position`. CLIP ViT-B/32, LPIPS AlexNet v0.1 and PyTorch-FID use 540 paired generated and reference frames. VBench calculates AQ, IQ and OC over all 120 cubemap face videos. This evaluation uses the A100 CUDA 12.4 inference image and the shared CUDA 11.7 scoring image. [ODVista data](https://github.com/Omnidirectional-video-group/ODVista) · [VBench source](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490)

```bash
python3 evaluation/odvista360/evaluate.py
```

| Archived metric | Value |
| --- | ---: |
| CLIP | 0.9247183 |
| LPIPS | 0.2711815 |
| FID | 92.70167 |
| VBench AQ | 0.4339354 |
| VBench IQ | 0.5608529 |
| VBench OC | 0.1788148 |
