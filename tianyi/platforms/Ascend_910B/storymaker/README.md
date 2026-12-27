# StoryMaker on Ascend 910B

The [sample request](../../../models/storymaker/sample-request.jsonl) pairs a portrait with a clothing mask. The runner downloads [StoryMaker](https://huggingface.co/RED-AIGC/StoryMaker), [CLIP](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K), [buffalo_l](https://huggingface.co/vladmandic/insightface-faceanalysis) and [SDXL](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0).

```bash
bash tianyi/platforms/Ascend_910B/storymaker/run.sh --requests /workspace/tianyi/models/storymaker/sample-request.jsonl
```

Measure [face identity](../../../../evaluation/coco_face_identity/) on 100 COCO captions.

```bash
python3 -m evaluation.coco_face_identity.evaluate_ascend910b --model storymaker
```
