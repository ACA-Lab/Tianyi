# StoryMaker

Generate a portrait from a reference image, clothing mask, and caption on one A100. The launcher fetches the adapter and CLIP encoder from Hugging Face and the SDXL 1.0 base from ModelScope. This uses the SDXL base recorded in the archived run.

Example inputs · [sample-request.jsonl](sample-request.jsonl) · [portrait.jpg](portrait.jpg) · [spacesuit-mask.png](spacesuit-mask.png)

```bash
GPU_ID=0 bash tianyi/models/storymaker/run.sh --requests /workspace/tianyi/models/storymaker/sample-request.jsonl
```

Each JSON line supplies `image`, `mask`, `prompt`, `seed`, and `output`. Outputs are 960×1280, with FP16 weights and 25 UniPC steps.

```bash
GPU_ID=0,1,2,3,4,5,6,7 python3 -m evaluation.coco_face_identity.evaluate --model storymaker
```

The evaluation uses one author-provided face and mask with 100 selected COCO val2014 person captions. The archived run scored **0.7275244960406901** with faces detected in **100 / 100** images. The score averages InsightFace buffalo_l identity cosine, with missing detections counted as zero. Training overlap is unknown.

[Author implementation](https://github.com/RedAIGC/StoryMaker/tree/a7ce766dc30753c126c14247989f8664daca0369) · [Adapter weights](https://huggingface.co/RED-AIGC/StoryMaker/blob/1891de38afa5dc40f5397e4ec123246ef078b487/mask.bin) · [COCO Captions](https://cocodataset.org/#captions-2015)
