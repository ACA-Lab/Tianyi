# Hi3D GSO evaluation

```bash
bash scripts/run_a100.sh a100-cu124-hi3d python -m evaluation.hi3d_gso.evaluate \
    --output-dir /outputs/hi3d_gso
```

The archived run selected five held-out views from the first ten fixed Google Scanned Objects. It kept inputs with elevation between −10° and 40°, and targets within 6° of the nominal 90°, 180°, or 270° orbit azimuth and 5° of the input elevation. Each nominal view maps to a frame on the 16-frame orbit. The archive records approximate camera alignment and possible differences in radius or field of view. [Frozen views](fixtures.json) · [GSO rendering archive](https://github.com/google-research/ibrnet#data)

PSNR and SSIM are averaged over the full RGB frames resized to 256 × 256 with Lanczos. The reported subset scores are **11.271393830925703 dB** PSNR and **0.7478169560432434** SSIM. Pass `--predictions` to score existing `<position>/second.mp4` files.

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The evaluator downloads the same GSO fixtures and runs both Hi3D stages before scoring.

```sh
python3 -m evaluation.hi3d_gso.evaluate_MUXIC500
```

Outputs and scores are written to `outputs/hi3d/gso_muxic500/` by default. [Hi3D inference](../../tianyi/platforms/MUXI_C500/hi3d/README.md)
