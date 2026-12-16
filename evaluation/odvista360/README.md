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

## CubeComposer on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/cubecomposer/README.md) and run the evaluator from the repository root. It downloads the ODVista360 test frames and CubeComposer captions, then generates 27 frames at 8 fps for each of the 20 trajectories.

~~~sh
python3 -m evaluation.odvista360.evaluate_MUXIC500
~~~

Under `outputs/cubecomposer_c500`, `reference_metrics.json` contains CLIP, LPIPS and FID for 540 paired frames. `vbench_metrics.json` contains the scores for 120 cube faces.

| Metric | C500 |
| --- | ---: |
| CLIP | 0.9247505 |
| LPIPS | 0.2751467 |
| FID | 95.54813 |
| VBench AQ | 0.4309973 |
| VBench IQ | 0.5552206 |
| VBench OC | 0.1786861 |
