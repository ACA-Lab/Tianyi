# Kolors FaceID Plus on MLU590

Kolors FaceID Plus generates a portrait from a reference face and a text prompt. It runs on one MLU590 using FP16 weights and FP32 VAE decoding. CPU offload keeps inactive components in host memory. InsightFace extracts the reference embedding on CPU.

## Inference

The launcher downloads the pinned Kolors base, FaceID Plus adapter, CLIP encoder, and InsightFace weights from Hugging Face.

Example input · [portrait.jpg](../../../models/kolors_faceid_plus/portrait.jpg)

```bash
MLU_CARD=0 bash tianyi/platforms/MLU_590/kolors_faceid_plus/run.sh \
  --image /workspace/tianyi/models/kolors_faceid_plus/portrait.jpg \
  --prompt 'Portrait in daylight' \
  --output /outputs/portrait.png
```

## Evaluation

```bash
MLU_CARD=0 python3 evaluation/coco_face_identity/evaluate_MLU590.py --model kolors_faceid_plus
```

The evaluator downloads COCO val2014 captions and the reference image, generates one image for each of 100 person captions, and writes the images and `metrics.json` under `outputs/kolors_faceid_plus/`. The archived mean identity cosine was 0.74987, with faces detected in 98 of 100 images. Missing faces count as zero.

[Author implementation](https://github.com/Kwai-Kolors/Kolors/tree/038818d244ed103056abd10f429729a26af4d239/ipadapter_FaceID) · [Adapter weights](https://huggingface.co/Kwai-Kolors/Kolors-IP-Adapter-FaceID-Plus) · [COCO Captions](https://cocodataset.org/#captions-2015)
