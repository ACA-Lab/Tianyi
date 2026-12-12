# Wan2.1 LongCat step 500 on MetaX C500

LongCat is a text-to-video LoRA for Wan2.1 T2V 1.3B. The step-500
checkpoint generates 81 frames at 832 × 480 and 16 fps.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and run from the
repository root. The first run downloads the [Wan2.1 base model](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b)
and [LongCat LoRA](https://huggingface.co/lightx2v/Wan2.1-T2V-1.3B-longcat-step500/tree/9eecd5cdb2d94abb0c524ec7f8b63083011b178b).

```sh
bash tianyi/platforms/MUXI_C500/wan21_longcat_step500/run.sh \
  --prompt 'a golden retriever playing in a sunny park' --seed 42 --output /outputs/retriever.mp4
```

The shared Wan sampler uses BF16, LoRA weight 1.0, 50 UniPC steps and
guidance 4.5. It keeps time embeddings, modulation tables and selected
normalization layers in FP32.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses the 15 original
prompts and a CPU generator with seeds 42 through 56. Both platforms use the
frame count, sampling steps and frame rate from the [author's settings](https://huggingface.co/lightx2v/Wan2.1-T2V-1.3B-longcat-step500/blob/9eecd5cdb2d94abb0c524ec7f8b63083011b178b/README.md#inference-code).

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_longcat_step500
```
