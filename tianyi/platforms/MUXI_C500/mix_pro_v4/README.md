# MIX-Pro V4 on MetaX C500

[MIX-Pro V4](https://huggingface.co/AIARTCHAN/MIX-Pro-V4) generates illustrations
from text with Stable Diffusion. The C500 launcher reuses the [A100 pipeline](../../../models/mix_pro_v4/infer.py)
and the VAE bundled with the checkpoint. It generates a 512 × 512 image in
FP16 with 20 DPM-Solver steps and guidance 7.5.

## Inference

Follow the [C500 setup](../README.md#setup) to build the shared image and
select a render node. The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/mix_pro_v4/run.sh \
  --prompt 'a lighthouse on a rocky coast at sunset' --seed 42 --output /outputs/mix_pro_v4.png
```

## Evaluation

Run [GenEval](../../../../evaluation/geneval/README.md) from the repository root.
The CPU evaluator scores one image per prompt and averages the accuracies
for 80 single-object and 20 two-object prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mix_pro_v4
```
