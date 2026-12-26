# COCO RGB caption alignment

The evaluator selects 100 evenly spaced image IDs from the COCO 2014 validation images with a caption and at least one person with five annotated keypoints. It uses the lowest caption ID for each image and seeds 42 through 141. Only the captions go into the model. [COCO annotations](https://cocodataset.org/#download)

For each caption the model writes a 512 × 512 RGB image and a depth PNG. CLIP ViT-L/14 scores the RGB image against that caption by cosine similarity. The reported value is the arithmetic mean of all 100 cosines. This protocol measures RGB alignment only. [CLIP weights](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

```sh
python3 evaluation/coco_person_rgbd/evaluate.py --model ldm3d
python3 evaluation/coco_person_rgbd/evaluate.py --model ldm3d_4c
```

On MetaX C500, set `MUXI_RENDER_DEVICE` to the allocated render node. The C500 run generates on the accelerator and scores the RGB images with FP32 CLIP on the CPU.

```sh
python3 evaluation/coco_person_rgbd/evaluate_MUXIC500.py --model ldm3d
python3 evaluation/coco_person_rgbd/evaluate_MUXIC500.py --model ldm3d_4c
```

The C500 run writes `samples.jsonl` and `metrics.json` under `outputs/<model>/coco_person_rgbd_muxic500/`.
