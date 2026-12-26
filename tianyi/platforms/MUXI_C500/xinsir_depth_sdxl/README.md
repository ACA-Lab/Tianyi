# Xinsir Depth ControlNet for SDXL on MetaX C500

Xinsir Depth ControlNet guides SDXL with the depth estimated from a reference
image. The shared A100 pipeline estimates depth in FP32 with DPT Hybrid MiDaS
and generates a 1024 × 1024 image in FP16 using 20 Euler steps, guidance 6.5
and a ControlNet scale of 0.8. The seed generator runs on the CPU.
[ControlNet](https://huggingface.co/xinsir/controlnet-depth-sdxl-1.0/tree/961552fa2913e3aa82cdfb32cb51bf182d95207c) · [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas/tree/11eaf7a1cf4bd70740697dbc216f98980c0aeb03)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. The launcher
downloads the model weights on first use.

Example input · [bench.jpg](../../../models/xinsir_depth_sdxl/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/xinsir_depth_sdxl/run.sh \
  --image /workspace/tianyi/models/xinsir_depth_sdxl/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

The GenEval launcher downloads the matching COCO validation images and
estimates their depth on C500. On the same 100 prompts, the C500 run scored
**0.675** and the A100 reference scored **0.700**.
[GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xinsir_depth_sdxl
```
