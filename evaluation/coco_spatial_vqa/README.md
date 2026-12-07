# COCO spatial VQA

The test asks whether a visible elbow, wrist, knee or ankle is above or below the nose of the largest person in each photo. The 100 COCO val2014 photos contain 50 examples of each answer. The frozen fixture records the original annotation ID, image digest and annotated vertical coordinates. [COCO images and keypoint annotations](https://cocodataset.org/#download) · [Questions](questions.jsonl)

Both keypoints have visibility 2 and their vertical separation is at least 8% of the person's bounding-box height. If another person appears, their annotated area must be less than 60% of the selected person's area.

```sh
python3 evaluation/coco_spatial_vqa/evaluate.py --model qwen25_vl_7b_awq
```

Two A100s process disjoint 50-image shards. The evaluator downloads each original JPEG, uses seed 42 plus its position and saves the full answer. Only a whole-word `above` or `below` matching the keypoint relation earns a point. Capitalization, surrounding whitespace and terminal punctuation are ignored. The output directory contains the 100 answers and overall and per-class counts.

On C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. One C500 answers the same 100 questions in fixture order. The original JPEGs, prompts, seeds and scoring rules are shared with A100. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.coco_spatial_vqa.evaluate_MUXIC500 --model qwen25_vl_7b_awq
```
