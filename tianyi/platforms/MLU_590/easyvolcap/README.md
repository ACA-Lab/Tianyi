# EasyVolcap ENeRFi on MLU590

EasyVolcap's ENeRFi model renders a new view from calibrated images. The launcher uses the published DTU checkpoint and expects a prepared EasyVolcap scene with camera files, images and masks. [Author code](https://github.com/zju3dv/EasyVolcap/tree/c8410c7d41b813a4fdc08fd38e47a4e5f4046656) · [Checkpoint](https://huggingface.co/dylanebert/EasyVolcap/tree/b49fa530f4dcde8de53b3e8295773bbf173ec5ca)

```bash
bash tianyi/platforms/MLU_590/easyvolcap/run.sh \
    --scene /outputs/scan103_target_23 --output-dir /outputs/generated
```

```bash
python3 evaluation/easyvolcap_dtu/evaluate_MLU590.py --model easyvolcap
```

The evaluation prepares four calibrated DTU views from scan 103. With the upstream seed 0 and a 0.25 render scale, EasyVolcap selects views 22 and 33 from candidates 15, 22 and 33 to render held-out view 23. PSNR and SSIM use the floating-point RGB render and are saved to `outputs/easyvolcap_dtu/metrics.json`. [DTU data](https://huggingface.co/datasets/saic3d/dtu_training)
