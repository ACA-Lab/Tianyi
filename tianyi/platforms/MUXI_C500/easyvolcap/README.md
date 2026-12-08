# EasyVolcap ENeRFi on MetaX C500

EasyVolcap ENeRFi renders a new camera view from three nearby images. The launcher downloads the DTU checkpoint and writes both a PNG and the floating-point render used for evaluation. JPEG decoding runs on CPU before the original RGB tensors are transferred to C500 for rendering. [EasyVolcap source](https://github.com/zju3dv/EasyVolcap/tree/c8410c7d41b813a4fdc08fd38e47a4e5f4046656) · [DTU weights](https://huggingface.co/dylanebert/EasyVolcap/tree/b49fa530f4dcde8de53b3e8295773bbf173ec5ca)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node, and supply a prepared EasyVolcap scene with source views first and the target at index 3.

```sh
bash tianyi/platforms/MUXI_C500/easyvolcap/run.sh \
  --scene /outputs/prepared_scene --output-dir /outputs/easyvolcap
```

The [DTU evaluation](../../../../evaluation/easyvolcap_dtu/README.md) prepares scan 103, renders target view 23 at 128 × 160, and reports PSNR and SSIM.

```sh
python3 -m evaluation.easyvolcap_dtu.evaluate_MUXIC500
```
