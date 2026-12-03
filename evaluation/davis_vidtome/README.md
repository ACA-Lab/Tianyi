# DAVIS watercolor video editing

```sh
python3 evaluation/davis_vidtome/evaluate.py --model vidtome
```

The evaluator rebuilds 15 DAVIS clips with 16 frames sampled uniformly across each sequence and encodes them at 8 fps. Each edit prompt appends a watercolor instruction to its source description. Seeds are 42 through 56 in input order. VidToMe writes 512 × 512 output frames. [Input preparation](../davis_video_vae) · [Source and edit descriptions](prompts.json)

CLIP ViT-L/14 encodes the 16 source JPEGs before video compression and the 16 edited PNGs. For each clip, the image and text embeddings are normalized and the framewise cosines averaged. The primary score averages edited-frame versus edit-prompt similarity across the 15 clips. Additional scores measure edited-frame versus source-description similarity and same-position source/output image similarity. The scores measure embedding alignment on unpaired video edits. [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)
