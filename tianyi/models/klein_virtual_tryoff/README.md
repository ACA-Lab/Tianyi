# FLUX.2 Klein Virtual Tryoff

The scored pipeline loads Klein Base 9B in BF16 with `low_cpu_mem_usage=False`, moves it to CUDA and fuses the virtual tryoff adapter at scale 1. The single-A100 run passes each source image directly, prepends `TRYOFF` to the instruction and renders at 768 × 1024 with 28 steps, guidance 5 and a CUDA generator. The judge sees the original instruction.

Example input · [mannequin.png](mannequin.png)

```sh
bash tianyi/models/klein_virtual_tryoff/run.sh \
  --image /workspace/tianyi/models/klein_virtual_tryoff/mannequin.png \
  --prompt 'Show the yellow shirt on a plain white background.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model klein_virtual_tryoff
```

All 22 base components match the scored ModelScope revision. Accept the gated base-model license to download it. The run used Diffusers 0.39.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3) · [Adapter revision](https://huggingface.co/fal/virtual-tryoff-lora/tree/3a950e5d5977558195da846418b34b2bfa5c7090)

Archived run `M000636-edit-31` generated and scored 50 images. Its ImgEdit Judge mean was **3.87/5 (0.774)**. The 13 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
