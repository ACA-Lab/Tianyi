# StoryMaker on MLU590

StoryMaker generates a portrait from a reference face, clothing mask and text prompt. The launcher downloads the pinned StoryMaker adapter and CLIP encoder from Hugging Face. It uses the same SDXL 1.0 base from ModelScope as the A100 evaluation.

## Inference

Example inputs · [sample-request.jsonl](../../../models/storymaker/sample-request.jsonl) · [portrait.jpg](../../../models/storymaker/portrait.jpg) · [spacesuit-mask.png](../../../models/storymaker/spacesuit-mask.png)

```bash
MLU_CARD=0 tianyi/platforms/MLU_590/storymaker/run.sh \
  --requests /workspace/tianyi/models/storymaker/sample-request.jsonl
```

The default is 960 × 1280, FP16 and 25 UniPC steps. InsightFace extracts the reference face on CPU.

## Evaluation

```bash
MLU_CARD=0 python3 evaluation/coco_face_identity/evaluate_MLU590.py --model storymaker
```

The evaluator downloads the author's reference and mask and selects 100 COCO val2014 captions. It writes the images and `metrics.json` under `outputs/storymaker/`. The archived MLU590 mean identity cosine was 0.73124. Missing faces count as zero.

[Author implementation](https://github.com/RedAIGC/StoryMaker/tree/a7ce766dc30753c126c14247989f8664daca0369) · [Adapter weights](https://huggingface.co/RED-AIGC/StoryMaker/tree/1891de38afa5dc40f5397e4ec123246ef078b487) · [COCO Captions](https://cocodataset.org/#captions-2015)
