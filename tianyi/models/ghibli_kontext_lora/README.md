# Ghibli Kontext LoRA

Each RGB input is resized to 1024 × 1024 and the pipeline retains its automatic resize option. The BF16 FLUX.1 Kontext [dev] pipeline uses model CPU offload, its FlowMatch Euler scheduler, 24 steps and guidance 3.5. It generates 1024 × 1024 pixels with each fixture's CPU seed. The archived adapter weight is 1.0. The model and Judge receive the original fixture instruction. [LoRA revision](https://huggingface.co/Kontext-Style/Ghibli_lora/tree/84d8dc2bffcc6af507814c5b3c2e21cbb90438c0) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/ghibli_kontext_lora/run.sh \
  --image /workspace/tianyi/models/ghibli_kontext_lora/portrait.jpg \
  --prompt 'Keep the expression and the pose.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model ghibli_kontext_lora
```

Archived run `M001027-edit-04` generated and scored all 50 images. Its ImgEdit Judge mean was **3.37/5 (0.674)**. The 12 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
