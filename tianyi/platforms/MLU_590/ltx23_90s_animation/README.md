# LTX-2.3 90s Animation on MLU590

[90s Animation](https://huggingface.co/vrgamedevgirl84/LTX_2.3_90s_Animation_Style_LoRa/tree/ae2db254afa656ce7843cacd0930d5e82ea03f0f)
is a style LoRA for generating animated clips from text. The [A100 workflow](../../../models/ltx23_90s_animation/workflow.json)
pairs LTX-2.3 22B Dev with the style LoRA at strength 1.0 and the distilled LoRA
at 0.5. Eight Euler ancestral CFG++ steps at CFG 4 produce 17 frames at
576 × 320 and 24 fps.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The runner downloads the checkpoint, Gemma encoder and both LoRAs from Hugging Face.
The denoiser runs in BF16 on MLU590. As on A100, the text encoder and VAE run on CPU.

```bash
tianyi/platforms/MLU_590/ltx23_90s_animation/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates one clip for
each of the 15 fixed prompts with seeds 42–56. The MLU590 image runs the
16 judges on CPU and reports their mean score.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx23_90s_animation
```
