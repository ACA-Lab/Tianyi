# COCO conditional generation

For each of 100 COCO 2014 validation photographs, the evaluator downloads the original JPEG and uses its lowest-ID caption. OpenCV extracts Canny edges at thresholds 100 and 200 from the full-resolution grayscale photograph. The model receives the RGB edge map resized with Lanczos to 768 × 576, the original caption and seed 42 plus its sample index. [Caption selection](../coco_person_rgbd) · [COCO](https://cocodataset.org/#download)

CLIP ViT-L/14 encodes batches of eight caption/output pairs. The primary score is the mean cosine of matching text and image embeddings. The scorer also compares generated Canny edges to the original map resized by nearest neighbor. A 3 × 3 square neighborhood permits one pixel of displacement in precision and recall. The second score averages F1 across the 100 images. [CLIP weights](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

```sh
python3 evaluation/coco_person_control/evaluate.py --model diffusers_canny_sdxl
```
