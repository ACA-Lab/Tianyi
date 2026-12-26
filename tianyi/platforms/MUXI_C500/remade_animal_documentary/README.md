# Remade Animal Documentary on MetaX C500

This Wan2.1 14B LoRA gives short clips the look of wildlife documentaries. The runner adds the adapter’s trigger phrase to the prompt.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
[Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) and the
[adapter](https://huggingface.co/Remade-AI/Animal-Documentary) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/remade_animal_documentary/run.sh \
  --prompt 'A fox walks through tall grass at dawn.' --seed 42 --output /outputs/remade_animal_documentary.mp4
```

The model generates 9 frames at 480 × 320 and 8 fps. It uses 12 UniPC steps,
guidance 6 and shift 5. The transformer runs in BF16 on one C500.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates one clip for
each of 15 prompts with seeds 42–56. The CPU scorer reports the mean of
16 dimension scores for this short-clip benchmark.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_animal_documentary
```
