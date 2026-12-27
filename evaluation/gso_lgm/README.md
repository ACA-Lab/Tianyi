# LGM on Google Scanned Objects

The evaluation uses the frozen 30-object subset of public IBRNet renderings. Four views reconstruct each object. The fifth is rendered at the held-out camera and scored on pixels with reference depth. The archived mean foreground PSNR was **10.629548708597818 dB**. [Frozen view list](fixtures.json)

```sh
bash scripts/run_a100.sh a100-cu124-lgm python -m evaluation.gso_lgm.evaluate
```

On MetaX C500, the shared image provides the MetaX rasterizer. The same four
conditioning views, held-out views and foreground masks are used.

```sh
python3 -m evaluation.gso_lgm.evaluate_MUXIC500 --model lgm
```

On Ascend 910B, the evaluator downloads the [IBRNet renderings](https://drive.google.com/uc?id=1tKHhH-L1viCvTuBO1xg--B_ioK7JUrrE), checks each input and renders the held-out views on the CPU.

```sh
bash tianyi/platforms/Ascend_910B/lgm/run.sh --evaluate
```
