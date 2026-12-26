# SV3D_p GSO-15

The frozen subset selects 15 objects and four target views per object from the 2021 IBRNet Google Scanned Objects RGB-D release. Depth supplies the alpha mask used to prepare each image. The exact target azimuths and elevations appear as nodes in each 21-frame camera path. [Dataset](https://github.com/googleinterns/IBRNet#e-google-scanned-objects)

```bash
scripts/run_a100.sh a100-cu124-sv3d-eval python -m evaluation.sv3d_gso15.evaluate prepare --work-dir /outputs/sv3d_gso15
GPU_ID=0 tianyi/models/sv3d_p/run.sh --requests /outputs/sv3d_gso15/requests.json
scripts/run_a100.sh a100-cu124-sv3d-eval python -m evaluation.sv3d_gso15.evaluate score --work-dir /outputs/sv3d_gso15
```

Preparation downloads the 7.48 GB RGB-D archive to the shared Torch cache and writes the conditioning images and target references. The inference batch assigns seeds 42–56 on one A100.

Scoring averages full-frame RGB PSNR, SSIM, MAE, RMSE and maximum absolute error across the 60 camera-matched target views. The archived mean PSNR was **15.464418313230823 dB**. Training overlap for these objects is unknown.

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. Use the same GSO objects, 21-frame camera paths, seeds and scoring as the A100 run.

~~~sh
python3 -m evaluation.sv3d_gso15.evaluate_MUXIC500
~~~
