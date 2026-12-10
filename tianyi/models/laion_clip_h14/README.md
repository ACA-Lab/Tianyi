# LAION CLIP ViT-H/14

The original FP32 Transformers checkpoint retains the position buffers stored in the release. One A100 scores batches of 16 images against all scientific names. Image-to-text Recall@1 on 100 flowering-plant photos was **0.39**. [Checkpoint](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/tree/1c2b8495b28150b8a4922ee1c8edee224c284c0c) · [Dataset and evaluation](../../../evaluation/inaturalist_text/README.md)

Example input · [orchid.jpg](orchid.jpg)

```sh
bash tianyi/models/laion_clip_h14/run.sh --image /workspace/tianyi/models/laion_clip_h14/orchid.jpg --text 'a wooden bench' 'a pine tree'
python3 evaluation/inaturalist_text/evaluate.py --model laion_clip_h14
```
