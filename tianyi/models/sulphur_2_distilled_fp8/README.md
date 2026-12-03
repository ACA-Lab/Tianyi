# Sulphur 2 Distilled FP8

Generate synchronized video and audio with the mixed FP8 checkpoint and Gemma 3 encoder. The distilled graph uses eight Euler ancestral CFG++ steps, CFG 1 and a tiled video VAE decode. [Publisher weights](https://huggingface.co/Civitai/Sulphur-2-distilled-fp8/tree/f5bc33f124af9e93dbdea5f3757f918dd102d53a) · [Workflow](workflow.json)

```sh
bash tianyi/models/sulphur_2_distilled_fp8/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sulphur_2_distilled_fp8/sample.mp4
```

Run `M000375-t2v-02` decoded all 15 clips of 65 frames at 576 × 320 and 24 fps. Its mean across 16 VBench dimensions was **0.703161**. [Frozen inputs and evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model sulphur_2_distilled_fp8
```
