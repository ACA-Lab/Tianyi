# Remade POV Driving on MetaX C500

[POV Driving](https://huggingface.co/Remade-AI/POV-Driving/tree/9d4a1cb9c1fea3f701ed48322e5c5bb8ab734960)
is a LoRA for first-person driving shots. The [A100 pipeline](../../../models/remade_pov_driving/)
merges the adapter into [Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4)
on CPU, then shards the transformer across two C500 cards. T5 runs on CPU.

## Inference

Set `MUXI_RENDER_DEVICES` to the two comma-separated render nodes allocated
in the same MXLink group. The shared `tianyi:muxic500` image downloads both
checkpoints from Hugging Face on the first run.

```sh
bash tianyi/platforms/MUXI_C500/remade_pov_driving/run.sh \
  --prompt 'A winding road seen through the windshield at sunrise.' \
  --seed 42 --output /outputs/remade_pov_driving/road.mp4
```

Each clip has 29 frames at 480 × 320 and 16 fps. The [sampling settings](../../../models/remade_pov_driving/config.json)
use 30 DPM++ steps, guidance 6 and shift 5 with BF16 attention.

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses 15 unmodified
prompts and seeds 42–56. The CPU evaluator reports the mean of 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_pov_driving
```
