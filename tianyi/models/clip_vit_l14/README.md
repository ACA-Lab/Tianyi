# CLIP ViT-L/14

The FP32 CLIP model processes 16 RGB images per batch alongside all 100 text prompts. The archive resolves equal scores in fixture order. Image-to-text Recall@1 on 100 flowering-plant photos was **0.45**. [Checkpoint](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41) · [Dataset and evaluation](../../../evaluation/inaturalist_text/README.md)

Example input · [orchid.jpg](orchid.jpg)

```sh
bash tianyi/models/clip_vit_l14/run.sh --image /workspace/tianyi/models/clip_vit_l14/orchid.jpg --text 'a wooden bench' 'a pine tree'
python3 evaluation/inaturalist_text/evaluate.py --model clip_vit_l14
```
