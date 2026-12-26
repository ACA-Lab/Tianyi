# IP-Adapter FaceID on MLU590

IP-Adapter FaceID generates a portrait from a reference face and a text prompt. It uses the same SD 1.5 adapter, Realistic Vision V5.1 base and MSE VAE as the A100 evaluation. The launcher downloads the pinned components from Hugging Face.

## Inference

Example input · [portrait.jpg](../../../models/ip_adapter_faceid/portrait.jpg)

```bash
MLU_CARD=0 tianyi/platforms/MLU_590/ip_adapter_faceid/run.sh \
  --image /workspace/tianyi/models/ip_adapter_faceid/portrait.jpg \
  --prompt 'A portrait in a garden in afternoon light' \
  --seed 42 --output /outputs/portrait.png
```

The model uses a Buffalo-L embedding and generates a 512 × 768 image in 30 DDIM steps with FP16 weights.

## Evaluation

```bash
MLU_CARD=0 python3 evaluation/coco_face_identity/evaluate_MLU590.py --model ip_adapter_faceid
```

The evaluator downloads 100 COCO val2014 captions and the reference image. AntelopeV2 scores the largest detected face in each output, with missing detections counted as zero. The archived MLU590 mean cosine was 0.45439, with faces detected in 99 of 100 images.

[Author code](https://github.com/tencent-ailab/IP-Adapter/tree/62e4af9d0c1ac7d5f8dd386a0ccf2211346af1a2) · [Adapter weights](https://huggingface.co/h94/IP-Adapter-FaceID/tree/43907e6f44d079bf1a9102d9a6e56aef7a219bae) · [COCO Captions](https://cocodataset.org/#captions-2015)
