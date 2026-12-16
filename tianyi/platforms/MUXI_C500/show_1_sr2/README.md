# Show-1 SR2 on MetaX C500

[Show-1 SR2](https://huggingface.co/showlab/show-1-sr2) is the final video
upscaler in the [five-stage Show-1 cascade](../../../models/show_1_sr1/).
The cascade starts with eight keyframes and interpolates them to 29 frames.
SR2 uses 50 steps at strength 0.8 to produce a 576 × 320 clip at 8 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to one allocated render node. Set `HF_TOKEN` to a token
with access to [DeepFloyd IF-II-L](https://huggingface.co/DeepFloyd/IF-II-L-v1.0).
The first run downloads all five checkpoints.

```sh
bash tianyi/platforms/MUXI_C500/show_1_sr2/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/show-1.mp4
```

## Evaluation

The [VBench evaluator](../../../../evaluation/vbench_t2v/README.md) runs
the full FP16 cascade for 15 prompts with CPU seeds 42–56. It scores the
final videos on CPU and averages 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model show_1_sr2
```
