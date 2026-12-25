# OpenNiji-V2

OpenNiji-V2 is a Stable Diffusion checkpoint trained on 180,000 illustrations.
The runner downloads [the checkpoint](https://huggingface.co/ShoukanLabs/OpenNiji-V2/tree/0f080a619bd929385229d7009fe7c4a4a173bdf0)
and the SD 1.5 configuration from Hugging Face. The text encoder, U-Net and
VAE come from OpenNiji-V2 and run in FP16 on one A100.

## Inference

The [default settings](config.json) use 512 × 512 pixels, 50 PNDM steps,
guidance 7.5 and an empty negative prompt. The seed controls the initial
noise drawn on the CPU.

```bash
bash tianyi/models/open_niji_v2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses seeds 42–141 for
the first 100 prompts. It reports the mean of the single-object and
two-object accuracies.

```bash
python3 evaluation/geneval/evaluate.py --model open_niji_v2
```
