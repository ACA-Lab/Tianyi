# StoryMaker on MetaX C500

StoryMaker generates a portrait from a reference face, clothing mask and
text prompt. Both archived runs use the same SDXL 1.0 base, StoryMaker
adapter and CLIP image encoder in FP16. Inference uses 25 UniPC steps,
guidance 7.5 and 960 × 1280 images.
[Author implementation](https://github.com/RedAIGC/StoryMaker/tree/a7ce766dc30753c126c14247989f8664daca0369) · [Published adapter](https://huggingface.co/RED-AIGC/StoryMaker/tree/1891de38afa5dc40f5397e4ec123246ef078b487)

## Inference

Build the shared C500 image and select the allocated render node. Put the
reference face, mask and request file in `outputs`. The launcher fetches
the pinned weights on first use.
[C500 setup](../whitebox_cartoonizer/README.md)

```json
{"image":"/outputs/reference.png","mask":"/outputs/mask.png","prompt":"A portrait in daylight.","seed":42,"output":"/outputs/portrait.png"}
```

Save the line as `outputs/requests.jsonl` and run the launcher.

```sh
bash tianyi/platforms/MUXI_C500/storymaker/run.sh --requests /outputs/requests.jsonl
```

## Evaluation

Both platforms use the same 100 COCO val2014 captions and the author's
reference face and mask. Scoring uses InsightFace buffalo_l on CPU and
assigns zero to a sample with no detectable face. The archived scores were
**0.72676** on C500 and **0.72752** on A100.
[COCO face identity evaluation](../../../../evaluation/coco_face_identity/README.md)

```sh
python3 -m evaluation.coco_face_identity.evaluate_MUXIC500 --model storymaker
```
