# PhotoMaker V1 on MLU590

[PhotoMaker V1](https://github.com/TencentARC/PhotoMaker/tree/060b4fcb10b76a4554edf565d6106b7e36c968f0) uses a reference face to generate portraits with SDXL.

## Inference

Run from the repository root with the shared MLU590 image and [A100 timestep tables](../chronoedit_14b/README.md#inference), including `freq256.f32` and `freq320.f32`. The first run downloads SDXL 1.0 from ModelScope and the [V1 adapter](https://huggingface.co/TencentARC/PhotoMaker/tree/f68f8e6309bf213d28d68230abff0ccc92de9f30) from Hugging Face. The [A100 settings](../../../models/photomaker_v1/config.json) use FP16, 16 Euler steps and identity merging from step 3 at 512 × 768.

Example input · [portrait.jpg](../../../models/photomaker_v1/portrait.jpg)

```sh
bash tianyi/platforms/MLU_590/photomaker_v1/run.sh \
  --image /workspace/tianyi/models/photomaker_v1/portrait.jpg \
  --prompt 'a portrait photo of a person img in a garden' \
  --seed 42 --output /outputs/portrait.png
```

## Evaluation

```sh
python3 evaluation/coco_face_identity/evaluate_MLU590.py --model photomaker_v1
```

The benchmark pairs 100 [COCO val2014 captions](https://cocodataset.org/#captions-2015) with the author's Lenna reference. The CPU buffalo_l detector found faces in 85 images on MLU590 and 84 on A100. Counting missed detections as zero, the mean identity cosine was **0.072603** and **0.070222**, respectively.
