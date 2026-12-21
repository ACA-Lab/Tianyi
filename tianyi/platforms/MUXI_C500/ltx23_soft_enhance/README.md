# LTX-2.3 Soft Enhance on MetaX C500

[Soft Enhance](https://huggingface.co/vrgamedevgirl84/LTX_2.3_Soft_Enhance_Style_LoRa)
is a style LoRA for [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3).
The [A100 workflow](../../../models/ltx23_soft_enhance/workflow.json)
combines the distilled LoRA at 0.5 and Soft Enhance at 0.25. It uses eight
Euler ancestral CFG++ steps with guidance 4 to generate 17 frames at
576 × 320 and 24 fps, with audio.

## Inference

Use the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) on a
C500 host with AVX-512F and AVX-512DQ. Set `MUXI_RENDER_DEVICE` to the
allocated render node. The launcher downloads the checkpoint, both LoRAs
and the [Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2)
from Hugging Face.

The sampler uses the same rounding table as Pyramid Flow. If you need
`outputs/a100-trig.npz`, generate it once on an A100 and copy it to
`outputs/` on the C500 host.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.pyramid_flow_sd3.capture_trig
```

Run from the repository root on C500.

```sh
bash tianyi/platforms/MUXI_C500/ltx23_soft_enhance/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/ltx23_soft_enhance/sample.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) runs each of the
15 prompts in a separate ComfyUI process with seeds 42–56. The CPU scorer
averages the scores across all 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_soft_enhance
```
