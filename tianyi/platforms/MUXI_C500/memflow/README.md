# MemFlow on MetaX C500

[MemFlow](https://github.com/KlingAIResearch/MemFlow) uses a latent memory
bank to keep generated video segments consistent. The [A100 entry point](../../../models/memflow/infer.py)
downloads the [base checkpoint and LoRA](https://huggingface.co/KlingTeam/MemFlow)
and [Wan 2.1 components](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B).
Both platforms use the [same BF16 settings](../../../models/memflow/config.json).

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The sampler uses
four denoising steps and generates 30 latent frames in blocks of three.
C500 uses its native random generator and Wan FlashAttention.

```sh
bash tianyi/platforms/MUXI_C500/memflow/run.sh \
  --prompt "A boat drifts across a lake" --seed 42 --output /outputs/boat.mp4
```

The output has 117 frames at 832 × 480 and 16 fps.

## Evaluation

The [VBench short-video evaluation](../../../../evaluation/vbench_t2v/README.md)
uses 15 prompts with seeds 42–56. The GPU mean over 16 dimensions was
**0.681850** on C500 and **0.676192** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model memflow
```
