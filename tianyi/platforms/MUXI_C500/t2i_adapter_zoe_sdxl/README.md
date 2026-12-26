# SDXL T2I-Adapter for Zoe depth on MetaX C500

The [TencentARC adapter](https://huggingface.co/TencentARC/t2i-adapter-depth-zoe-sdxl-1.0) guides [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) with a relative depth map. Use light shades for nearby objects and dark shades for distant ones.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. Place the [A100 rounding table](../pyramid_flow_sd3/README.md#inference) `a100-trig.npz` in `outputs/`. The launcher downloads the model weights on first use.

Example input · [room-depth-control.png](../../../models/t2i_adapter_zoe_sdxl/room-depth-control.png)

~~~sh
bash tianyi/platforms/MUXI_C500/t2i_adapter_zoe_sdxl/run.sh \
  --image /workspace/tianyi/models/t2i_adapter_zoe_sdxl/room-depth-control.png \
  --prompt 'A blue box in a small room' \
  --seed 42 --output /outputs/scene.png
~~~

The [A100 preset](../../../models/t2i_adapter_zoe_sdxl/config.json) generates a 512 × 512 image with FP16 weights, 20 Euler steps, guidance 5 and adapter scale 0.8.

## Evaluation

The [synthetic depth evaluation](../../../../evaluation/synthetic_depth/README.md) compares the estimated depth in each image with the foreground layers in the input map.

~~~sh
python3 -m evaluation.synthetic_depth.evaluate_MUXIC500 --model t2i_adapter_zoe_sdxl
~~~
