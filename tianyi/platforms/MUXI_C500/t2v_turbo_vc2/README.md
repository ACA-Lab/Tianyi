# T2V-Turbo VC2 on MetaX C500

[T2V-Turbo VC2](https://huggingface.co/jiachenli-ucsb/T2V-Turbo-VC2)
uses a distilled LoRA to generate short videos in four steps. The C500 runner
uses the [A100 pipeline](../../../models/t2v_turbo_vc2/infer.py) with the
[VideoCrafter2 checkpoint](https://huggingface.co/VideoCrafter/VideoCrafter2).
It adapts masked text attention and temporal group normalization for MACA.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned card. The launcher fetches the
pinned author code and downloads both checkpoints from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/t2v_turbo_vc2/run.sh \
  --prompt 'A dog rides in a boat' --seed 42 --output /outputs/boat.mp4
```

The BF16 sampler uses guidance 7.5 and generates 16 frames at 512 × 320
and 8 fps.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts
with seeds 42–56. The CPU evaluator averages the 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model t2v_turbo_vc2
```
