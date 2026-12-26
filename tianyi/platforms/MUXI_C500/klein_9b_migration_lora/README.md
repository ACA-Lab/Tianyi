# FLUX.2 Klein 9B Migration LoRA on MetaX C500

The [FLUX.2 Klein 9B Migration LoRA](https://huggingface.co/dx8152/Flux2-Klein-9B-Migration/tree/fe976c17a806ea5499a9bde79c4910cab646659d)
edits a single RGB image using a text instruction. The distilled
[FLUX.2 Klein 9B model](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/92196c8e11f7b6cf2b7493e037d8c5345c559216)
loads `Klein-Migration.safetensors` at scale 0.8 and runs in BF16 with CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. Export `HF_TOKEN` with access to the base model.

Example input · [castle.jpg](../../../models/klein_9b_migration_lora/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/klein_9b_migration_lora/run.sh \
  --image /workspace/tianyi/models/klein_9b_migration_lora/castle.jpg \
  --prompt 'Turn the castle into a pencil drawing.' \
  --seed 42 --output /outputs/edit.png
```

The pipeline generates a 1024 × 1024 image in four steps with guidance 1.
The random generator runs on the C500.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 edits with seeds
42–91. The normalized score was **0.760** on C500 and **0.754** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_9b_migration_lora
```
