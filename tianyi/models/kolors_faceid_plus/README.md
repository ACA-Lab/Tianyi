# Kolors FaceID Plus

Generate a portrait from a reference face and prompt on one A100. The launcher fetches the pinned Kolors base and FaceID Plus adapter. The pipeline runs in FP16 with FP32 VAE decoding.

Example input · [portrait.jpg](portrait.jpg)

```bash
GPU_ID=0 bash tianyi/models/kolors_faceid_plus/run.sh \
    --image /workspace/tianyi/models/kolors_faceid_plus/portrait.jpg --prompt "Portrait in daylight" --output /outputs/portrait.png
```

```bash
GPU_ID=0,1,2,3,4,5,6,7 python3 -m evaluation.coco_face_identity.evaluate --model kolors_faceid_plus
```

The archived run generated one image per caption for 100 COCO val2014 person captions, with a shared Lenna reference. Each A100 processes a separate shard. The reference and output embeddings use InsightFace antelopev2. Missing faces score zero. The mean cosine was **0.7365327528192815**, with faces detected in **97 / 100** images. Training overlap is unknown.

[Author implementation](https://github.com/Kwai-Kolors/Kolors/tree/038818d244ed103056abd10f429729a26af4d239/ipadapter_FaceID) · [Adapter weights](https://huggingface.co/Kwai-Kolors/Kolors-IP-Adapter-FaceID-Plus) · [COCO Captions](https://cocodataset.org/#captions-2015)
