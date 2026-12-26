# FLUX.1-dev Surface Normals ControlNet on MetaX C500

[Jasper's ControlNet](https://huggingface.co/jasperai/Flux.1-dev-Controlnet-Surface-Normals) guides [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) with an RGB surface normal map and a caption. The [A100 pipeline](../../../models/flux_surface_normals_controlnet/infer.py) runs in BF16 with model CPU offload. Both platforms use 28 steps, guidance 3.5 and ControlNet scale 0.6 at 512 × 512.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) to build the shared image and select a card. The first run downloads the base model from ModelScope and the ControlNet weights from Hugging Face.

Example input · [normals.png](../../../models/flux_surface_normals_controlnet/normals.png)

```sh
bash tianyi/platforms/MUXI_C500/flux_surface_normals_controlnet/run.sh \
  --image /workspace/tianyi/models/flux_surface_normals_controlnet/normals.png \
  --prompt 'A ceramic mug' \
  --seed 42 --output /outputs/giraffes.png
```

## Evaluation

The [COCO evaluation](../../../../evaluation/coco_control/README.md#normalbae) uses NormalBae on CPU to estimate normals for ten COCO photos and their generated counterparts. It reports the mean cosine similarity of the paired maps.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model flux_surface_normals_controlnet
```
