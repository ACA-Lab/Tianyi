# LTX-2 Clay Stop Motion on MLU590

[Clay Stop Motion](https://huggingface.co/oumoumad/clay-stop-motion-lora-ngtvspc/tree/5fc7d38796412e7b0d89a399532c4d58b4047145)
is a LoRA for generating clay animation from text. The [A100 workflow](../../../models/ltx19_t2v_workflow.json)
pairs the LTX-2 19B FP8 checkpoint with the style LoRA at strength 1.0 and the
distilled LoRA at 0.5. Eight Euler ancestral CFG++ steps at CFG 4 produce
65 frames at 576 × 320 and 24 fps.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The runner downloads the checkpoint, Gemma encoder and both LoRAs from Hugging Face.
The denoiser runs in BF16 on MLU590. The VAE decodes in FP32 on CPU.

```bash
tianyi/platforms/MLU_590/ltx2_clay_stop_motion/run.sh \
    --prompt 'NGTVSPC. A clay gardener waters a sunflower.' --seed 42 --output /outputs/garden.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with seeds 42–56.
As on A100, the prompts omit the `NGTVSPC` trigger. The MLU590 image runs all
16 judges on CPU and reports the mean of their scores.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx2_clay_stop_motion
```
