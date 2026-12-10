# FLUX.2 Klein Base 9B 360° ERP Outpaint

The ComfyUI workflow uses the FP8 base, BF16 Qwen3 8B encoder and panorama adapter at strength 0.9. The one-A100 run used 20 Euler steps, the simple schedule and CFG 5. Accept the base model terms on Hugging Face and set `HF_TOKEN`. Single-image inference takes a 2048 × 1024 green equirectangular reference. [Adapter](https://huggingface.co/nomadoor/flux-2-klein-9B-360-erp-outpaint-lora/tree/64b1a5d1e2dea2d9173a5ea46e09645672e2acfb) · [Base and access terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8/tree/5fe9c6fba7d9726cf82304f4986c51144ae5c2d7)

Example input · [room-panorama-condition.png](room-panorama-condition.png)

```bash
bash tianyi/models/klein_9b_360_erp_outpaint/run.sh --image /workspace/tianyi/models/klein_9b_360_erp_outpaint/room-panorama-condition.png \
    --prompt 'Fill the green spaces according to the image. Outpaint as a seamless 360 equirectangular panorama (2:1). Keep the horizon level. Match left and right edges.' \
    --output /outputs/panorama.png
python3 -m evaluation.imgedit_erp.evaluate --model klein_9b_360_erp_outpaint
```

Evaluation downloads the 50 ImgEdit source images, projects them through a 30° horizontal field of view, and gives the Judge each projected reference and generated panorama. The archived `M001367-edit-02` mean was **4.05/5 (0.81)** on this panorama task. [Projection source](https://github.com/nomadoor/ComfyUI-Panorama-Stickers/tree/e28d873e8ad7c965a62d4177f87e36510b313162)
