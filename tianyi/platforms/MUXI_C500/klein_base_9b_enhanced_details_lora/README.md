# FLUX.2 Klein Base 9B Enhanced Details on MetaX C500

The [Enhanced Details LoRA](https://huggingface.co/dx8152/Flux2-Klein-9B-Enhanced-Details) adds fine detail to instruction-guided image edits. The BF16 pipeline uses the adapter at its default strength and offloads model components to the CPU. The last projection rounds four partial products to BF16 and sums them in FP32 to match the A100 output.

## Inference

Accept the [base model terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) and set `HF_TOKEN`. The [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) downloads both weights on first use.

Example input · [castle.jpg](../../../models/klein_base_9b_enhanced_details_lora/castle.jpg)

```sh
tianyi/platforms/MUXI_C500/klein_base_9b_enhanced_details_lora/run.sh \
  --image /workspace/tianyi/models/klein_base_9b_enhanced_details_lora/castle.jpg \
  --prompt 'Sharpen the outlines of the towers.' \
  --seed 42 --output /outputs/result.png
```

The model takes the original RGB image and generates a 512 × 512 edit in 12 steps at guidance scale 4.

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_base_9b_enhanced_details_lora
```

The standalone [ImgEdit evaluation](../../../../evaluation/imgedit/README.md) uses 50 instructions and CPU seeds 42–91. The normalized Judge mean was **0.582** on C500 and **0.578** in the A100 archive.
