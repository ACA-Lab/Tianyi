# lllyasviel/sd-controlnet-normal

M001184 uses the SD 1.5 EMA checkpoint, its CLIP text encoder and a dedicated ControlNet. Inference runs on one A100 at 512 × 512 with FP16, 20 UniPC steps and CFG 7. [ControlNet weights](https://huggingface.co/lllyasviel/sd-controlnet-normal/tree/1cbed9b3ca84422e4a2f23c14b9f5a114742b31d)

DPT Hybrid MiDaS predicts relative depth for each COCO photograph. The condition uses Sobel gradients with the original 0.4 background threshold and the constant Z component 2π. The scorer applies the same method to generated images, decodes the RGB normal vectors and averages their cosine similarity over valid pixels. This measures consistency with estimated normals. [Depth model](https://huggingface.co/Intel/dpt-hybrid-midas/tree/11eaf7a1cf4bd70740697dbc216f98980c0aeb03)

Example input · [mug-normals.png](mug-normals.png)

```sh
bash tianyi/models/sd_controlnet_normal_coco25/run.sh \
  --image /workspace/tianyi/models/sd_controlnet_normal_coco25/mug-normals.png \
  --prompt 'A blue ceramic mug.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 evaluation/coco_control/evaluate.py --model sd_controlnet_normal_coco25
```

Archived run `M001184-normal25-20261128` scored **0.8078695428** across 25 images.
