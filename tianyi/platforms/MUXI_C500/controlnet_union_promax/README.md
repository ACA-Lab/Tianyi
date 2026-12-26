# ControlNet Union SDXL ProMax on MetaX C500

[ControlNet Union ProMax](https://huggingface.co/brad-twinkl/controlnet-union-sdxl-1.0-promax) uses a depth map to guide the layout of an image. The [A100 pipeline](../../../models/controlnet_union_promax/infer.py) selects depth mode 1 and runs SDXL in FP16 with model CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads [SDXL Base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) from ModelScope and the ControlNet weights from Hugging Face.

The command writes four 512 × 512 images to `outputs/generated/` using 20 steps and guidance 7.5.

Example input · [room-depth-control.png](../../../models/controlnet_union_promax/room-depth-control.png)

```sh
bash tianyi/platforms/MUXI_C500/controlnet_union_promax/run.sh \
  --image /workspace/tianyi/models/controlnet_union_promax/room-depth-control.png \
  --prompt 'A sunlit room with oak floors.' \
  --seed 42 --output /outputs/generated
```

## Evaluation

[MultiGen depth](../../../../evaluation/multigen_depth/README.md) uses the first 50 validation prompts and depth maps. The runner sets seed 42 once for the full sequence. DPT-Large estimates depth for all 200 images.

```sh
python3 -m evaluation.multigen_depth.evaluate_MUXIC500
```
