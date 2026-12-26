# ImageDream on MLU590

ImageDream takes one reference image and a text prompt and generates four views around the object. This entry uses the public Diffusers port in FP16, with 20 DDIM steps at 256 × 256. [Model](https://huggingface.co/dylanebert/multi-view-diffusion/tree/3916e5568b2ee54ea8a81ce4961609158b2c464d)

## Inference

Example input · [object.png](../../../models/multi_view_diffusion/object.png)

```sh
bash tianyi/platforms/MLU_590/imagedream/run.sh \
  --image /workspace/tianyi/models/multi_view_diffusion/object.png \
  --prompt 'A ceramic mug' \
  --output-dir /outputs/imagedream
```

## Evaluation

```sh
python3 evaluation/imagedream_views/evaluate_MLU590.py --model imagedream
```

The evaluator downloads two input images from the paper's examples and computes FP32 CLIP image cosine similarity between each input and its four generated views. [Input images](https://huggingface.co/datasets/Peng-Wang/ImageDream/tree/2768890ce2e055504ca68bb84c4a400ce40c9f76/Tab1Results/diffuse/sd-xl)
