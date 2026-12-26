# TencentARC T2I Adapter Lineart SDXL on MetaX C500

The [TencentARC lineart adapter](https://huggingface.co/TencentARC/t2i-adapter-lineart-sdxl-1.0/tree/5f1f33b049b96fa599f0aa3d77b31dbef5095e97)
guides [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)
with a line drawing. The lines set the layout and the prompt describes
the scene.

## Inference

[Build the shared C500 image](../README.md#setup)
and select the render node assigned to your card. The first run downloads
the adapter from Hugging Face and SDXL from ModelScope.

Supply a 512 × 512 line map. The [A100 pipeline](../../../models/t2i_adapter_lineart_sdxl/infer.py)
uses FP16 weights, 30 Euler ancestral steps, guidance 7.5 and adapter scale
0.8 throughout sampling. SDXL keeps its default VAE upcasting for decoding.

Example input · [lineart.png](../../../models/t2i_adapter_lineart_sdxl/lineart.png)

```sh
bash tianyi/platforms/MUXI_C500/t2i_adapter_lineart_sdxl/run.sh \
  --image /workspace/tianyi/models/t2i_adapter_lineart_sdxl/lineart.png \
  --prompt 'A wooden bench in a park' \
  --seed 42 --output /outputs/lineart.png
```

## Evaluation

The [COCO lineart benchmark](../../../../evaluation/coco_control/README.md#tencentarc-lineart-adapter)
compares the lines in each generated image with its input map on 25 photos.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model t2i_adapter_lineart_sdxl
```
