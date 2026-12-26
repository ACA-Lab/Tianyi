# Virtual Tryoff on MLU590

[fal's Virtual Tryoff LoRA](https://huggingface.co/fal/virtual-tryoff-lora) turns a photo of someone wearing a garment into a product image. The launcher downloads the adapter and [FLUX.2 Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) at the [pinned revisions](../../../models/klein_virtual_tryoff/config.json).

## Inference

The pipeline adds `TRYOFF` to your instruction and fuses the LoRA at strength 1. It runs 28 steps in BF16 with guidance 5 and saves a 768 × 1024 image.

The initial noise uses the shared A100 sine and cosine tables. On a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

Example input · [mannequin.png](../../../models/klein_virtual_tryoff/mannequin.png)

```bash
bash tianyi/platforms/MLU_590/klein_virtual_tryoff/run.sh \
  --image /workspace/tianyi/models/klein_virtual_tryoff/mannequin.png \
  --prompt 'Show the yellow shirt on a plain white background.' \
  --seed 42 --output /outputs/jacket.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images and seeds 42–91. The judge receives each original instruction without the trigger word. The same A100 judge scored the MLU outputs **0.762** and the A100 outputs **0.774**. The command below runs both stages on MLU590.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model klein_virtual_tryoff
```
