# FLUX.2 Klein Base 9B Distill LoRA on MetaX C500

This rank-256 LoRA adapts FLUX.2 Klein Base 9B for instruction-guided edits of a reference image.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Accept the [base model terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) and set `HF_TOKEN` before the first download.

Example input · [castle.jpg](../../../models/klein_base_9b_distill_lora/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/klein_base_9b_distill_lora/run.sh \
  --image /workspace/tianyi/models/klein_base_9b_distill_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The BF16 pipeline uses model CPU offload and applies the adapter at strength 0.3. It generates one 1024 × 1024 image in 50 steps with guidance 4.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) generates 50 edits with seeds 42–91. The judge scores each result on three dimensions for its edit type.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_base_9b_distill_lora
```
