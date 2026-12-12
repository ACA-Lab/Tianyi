# Wan2.1 LongCat step 1500 on MetaX C500

LongCat is a LoRA for Wan2.1 T2V 1.3B that improves motion and prompt
alignment. The step-1500 checkpoint generates 81 frames at 832 × 480
and 16 fps.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and run from the
repository root. The first run downloads the [Wan2.1 base model](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b)
and [LongCat LoRA](https://huggingface.co/lightx2v/Wan2.1-T2V-1.3B-longcat-step1500/tree/791dc13f1e672d4643c736b273d8c91a85da6b40).

```sh
bash tianyi/platforms/MUXI_C500/wan21_longcat_step1500/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The shared Wan sampler uses BF16, LoRA weight 1.0, 50 UniPC steps and
guidance 4.5. It keeps time embeddings, modulation tables and selected
normalization layers in FP32.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses the 15 original
prompts and a CPU generator with seeds 42 through 56. Both platforms were
retested with the [author's settings](https://huggingface.co/lightx2v/Wan2.1-T2V-1.3B-longcat-step1500/blob/791dc13f1e672d4643c736b273d8c91a85da6b40/README.md#inference-code).

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_longcat_step1500
```
