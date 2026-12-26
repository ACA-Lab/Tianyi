# Intel LDM3D on MLU590

LDM3D generates a color image and a 16-bit depth map from the same caption.
The launcher downloads Intel's checkpoint from Hugging Face and writes
`rgb.png` and `depth.png`. It uses FP16, 50 DDIM steps, and guidance 7.5.
[Intel checkpoint](https://huggingface.co/Intel/ldm3d/tree/6ac14146d5f6751f407241a52f68d958d2102c9a)

## Inference

```sh
bash tianyi/platforms/MLU_590/ldm3d/run.sh --prompt "Two giraffes in a room with people looking at them." --seed 42 --output-dir /outputs/ldm3d
```

## Evaluation

```sh
python3 evaluation/coco_person_rgbd/evaluate_MLU590.py --model ldm3d
```

Evaluation uses 100 captions from COCO 2014 validation and reports the mean
CLIP ViT-L/14 cosine similarity for the color images.
[COCO evaluation](../../../../evaluation/coco_person_rgbd/README.md)
