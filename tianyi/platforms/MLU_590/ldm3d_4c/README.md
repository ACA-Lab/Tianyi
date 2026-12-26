# Intel LDM3D-4C on MLU590

LDM3D-4C generates a 512 × 512 color image and a depth map from one caption.
The four-channel VAE returns one normalized depth channel, which both launchers
save as a 16-bit PNG. Inference uses Intel's Hugging Face checkpoint, FP16,
50 DDIM steps, and guidance 7.5.
[Intel checkpoint](https://huggingface.co/Intel/ldm3d-4c/tree/c13fe5cac0fbd103ac5bbc8ec3909befbad8159e)

## Inference

```sh
bash tianyi/platforms/MLU_590/ldm3d_4c/run.sh --prompt "Two giraffes in a room with people looking at them." --seed 42 --output-dir /outputs/ldm3d_4c
```

## Evaluation

```sh
python3 evaluation/coco_person_rgbd/evaluate_MLU590.py --model ldm3d_4c
```

Evaluation uses 100 captions from COCO 2014 validation. It reports the mean
CLIP ViT-L/14 cosine similarity for the RGB images.
[COCO evaluation](../../../../evaluation/coco_person_rgbd/README.md)
