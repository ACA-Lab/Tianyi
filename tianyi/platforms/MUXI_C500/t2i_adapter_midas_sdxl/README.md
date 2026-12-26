# SDXL T2I-Adapter MiDaS Depth on MetaX C500

This adapter guides SDXL with the depth of a reference image.
[MiDaS DPT Hybrid](https://huggingface.co/Intel/dpt-hybrid-midas/tree/11eaf7a1cf4bd70740697dbc216f98980c0aeb03)
estimates depth in FP32. The [A100 pipeline](../../../models/t2i_adapter_midas_sdxl/)
resizes the prediction to 512 × 512 and normalizes each map separately.
The FP16 adapter and SDXL generate a 1024 × 1024 image with 20 Euler steps,
guidance 5.0, adapter scale 0.8 and conditioning factor 1.0. The random
generator runs on the selected card and the VAE decodes in FP32.

Use the shared [C500 image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads MiDaS,
[the adapter](https://huggingface.co/TencentARC/t2i-adapter-depth-midas-sdxl-1.0/tree/c3307da33f4e7f0f9b30a92c3161c75897cff190)
and [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c).

Example input · [bench.jpg](../../../models/t2i_adapter_midas_sdxl/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/t2i_adapter_midas_sdxl/run.sh \
  --image /workspace/tianyi/models/t2i_adapter_midas_sdxl/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

[GenEval100](../../../../evaluation/geneval/README.md) downloads the matching
COCO val2014 photos, computes depth on C500 and scores the generated images
on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model t2i_adapter_midas_sdxl
```
