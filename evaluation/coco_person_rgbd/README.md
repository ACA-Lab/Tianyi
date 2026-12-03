# COCO RGB caption alignment

The evaluator selects 100 evenly spaced image IDs from the COCO 2014 validation images with a caption and at least one person with five annotated keypoints. It uses the lowest caption ID for each image and seeds 42 through 141. Only the captions go into the model. [COCO annotations](https://cocodataset.org/#download)

For each caption the model writes a 512 × 512 RGB image and a depth PNG. CLIP ViT-L/14 scores the RGB image against that caption by cosine similarity. The reported value is the arithmetic mean of all 100 cosines. This protocol measures RGB alignment only. [CLIP weights](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

```sh
python3 evaluation/coco_person_rgbd/evaluate.py --model ldm3d
```
