# Intel LDM3D

Generate an RGB image and a 16-bit depth PNG from the same caption. The six-channel VAE packs depth into two bytes. The recorded run used DDIM for 50 steps with CFG 7.5 and FP16 on one A100. [Intel checkpoint](https://huggingface.co/Intel/ldm3d/tree/6ac14146d5f6751f407241a52f68d958d2102c9a)

```sh
bash tianyi/models/ldm3d/run.sh --prompt "Two giraffes in a room with people looking at them." --seed 42 --output-dir /outputs/ldm3d
python3 evaluation/coco_person_rgbd/evaluate.py --model ldm3d
```

Mean CLIP ViT-L/14 cosine similarity was **0.27242153242230416** across 100 COCO validation captions. The score covers the RGB outputs. [Evaluation](../../../evaluation/coco_person_rgbd)
