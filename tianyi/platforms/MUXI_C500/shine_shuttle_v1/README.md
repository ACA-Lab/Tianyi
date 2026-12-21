# SHINE SHUTTLE V1 on MetaX C500

[SHINE SHUTTLE](https://huggingface.co/DREX-Institute/SHINE_SHUTTLE-V1)
adds motion to text-generated scenes with an AnimateDiff LoRA. The
[A100 pipeline](../../../models/shine_shuttle_v1/infer.py) applies the
adapter at scale 0.5. On C500, large attention operations run in smaller
batches to keep the computation in FP32.

## Inference

Follow the [C500 setup](../README.md#setup) and select one card. The first
run downloads EpicRealism, the motion adapter and LoRA from Hugging Face
and the SD 1.5 configuration from ModelScope.

```sh
bash tianyi/platforms/MUXI_C500/shine_shuttle_v1/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

Each clip contains 49 frames at 848 × 480 and 16 fps. Sampling uses 30 DDIM
steps and guidance 7.5.

## Evaluation

The [VBench evaluator](../../../../evaluation/vbench_t2v/README.md) generates
15 clips with CPU seeds 42–56 and averages 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model shine_shuttle_v1
```
