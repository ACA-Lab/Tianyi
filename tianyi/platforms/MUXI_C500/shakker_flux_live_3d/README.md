# Shakker FLUX Live 3D

Live 3D is a LoRA for generating 3D-rendered illustrations with FLUX.1-dev. C500 and A100 use the same LoRA at scale 1.0, FP16 denoising and FP32 VAE decoding. The pipeline generates 1024 × 1024 images with 28 FlowMatch Euler steps, shift 3.0, guidance 3.5 and a CPU random generator. [Published LoRA](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-live-3D/tree/5f487d6ff68d6b94ff41a90ff5c6ab7fd5c4a66b)

Use the shared C500 image with `MUXI_RENDER_DEVICE` set to your allocated render node. The launcher downloads the base checkpoint from ModelScope and the LoRA from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/shakker_flux_live_3d/run.sh \
  --prompt 'a 3D-rendered illustration of a small lighthouse' --seed 42 --output /outputs/lighthouse.png
```

The separate evaluation generates images for the frozen 100 prompts. GenEval scored 0.83125 on C500 and 0.82500 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_live_3d
```
