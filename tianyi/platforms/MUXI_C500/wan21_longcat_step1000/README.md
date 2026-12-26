# Wan2.1 LongCat step 1000 on MetaX C500

LongCat is a LoRA trained on Wan2.1 T2V 1.3B to improve motion and prompt
alignment. The step-1000 checkpoint generates 81 frames at 832 × 480 and
16 fps from a text prompt.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md), then run this
command from the repository root. The first run downloads the
[Wan2.1 base model](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b)
and [LongCat LoRA](https://huggingface.co/lightx2v/Wan2.1-T2V-1.3B-longcat-step1000/tree/c6b89d290401bba9587d532723544678c92f691e).

```sh
bash tianyi/platforms/MUXI_C500/wan21_longcat_step1000/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The C500 launcher uses the A100 sampler with LoRA weight 1.0, 50 UniPC
steps and guidance 4.5. Wan uses BF16 and keeps its time embeddings,
modulation tables and selected normalization layers in FP32.

## Evaluation

Run the [VBench evaluation](../../../../evaluation/vbench_t2v/README.md)
on the 15 original prompts with a CPU generator seeded from 42 to 56.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_longcat_step1000
```
