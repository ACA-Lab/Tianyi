# FLUX.2 Klein Base 9B Enhanced Details LoRA

The runner passes the original RGB fixture and unchanged instruction to the BF16 Klein pipeline with model CPU offload. The adapter uses its default scale. Sampling uses 512 × 512 output, 12 steps, guidance 4.0 and the fixture’s CPU seed. The 22 base pipeline files match the [archived base release](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-base-9B/files?Revision=7f8ed8ad7bf5edb595bd778bc91f3fb377134f8e). Accept the gated base-model license before running. The adapter bytes match the [scored ModelScope release](https://modelscope.cn/models/dx8152/Flux2-Klein-9B-Enhanced-Details/files?Revision=a030229227dad19a01252416e546a33c80810ccb). [Adapter revision](https://huggingface.co/dx8152/Flux2-Klein-9B-Enhanced-Details/tree/f99afe6f7c1f2c8bf41be0562856241cf6ff41a7) · [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/klein_base_9b_enhanced_details_lora/run.sh \
  --image /workspace/tianyi/models/klein_base_9b_enhanced_details_lora/castle.jpg \
  --prompt 'Sharpen the outlines of the towers.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model klein_base_9b_enhanced_details_lora
```

Archived run `M000544-edit-03` generated and scored all 50 images. Its ImgEdit Judge mean was **2.89/5 (0.578)**. The 10 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
