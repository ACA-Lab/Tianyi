# LAION CLIP ViT-H/14 on MLU590

This CLIP model scores how closely a caption matches an image. The runner uses the [LAION-2B ViT-H/14 checkpoint](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/tree/1c2b8495b28150b8a4922ee1c8edee224c284c0c) in FP32.

```sh
bash tianyi/platforms/MLU_590/laion_clip_h14/run.sh --image /outputs/orchid.jpg --text 'an orchid' 'a pine tree'
```

```sh
python3 evaluation/inaturalist_text/evaluate_MLU590.py --model laion_clip_h14
```

The benchmark pairs 100 iNaturalist photos with their scientific names. It reports Recall@1 and Recall@5 for both image and text queries. [Dataset and scoring](../../../../evaluation/inaturalist_text/README.md)
