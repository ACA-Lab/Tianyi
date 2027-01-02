# Haru no Sumi on MetaX C500

[Haru no Sumi](https://huggingface.co/DeltaAtlas/Haru_no_Sumi) is a Stable
Diffusion 1.5 checkpoint for ink and woodblock-style illustrations. The
[A100 configuration](../../../models/haru_no_sumi/config.json) uses the
checkpoint's VAE and a separate CLIP text encoder. The FP16 pipeline runs
20 PNDM steps at 512 × 512 with guidance 7.5.

## Inference

[Build the shared image and select a card](../README.md#setup). Follow the
[noise table instructions](../pyramid_flow_sd3/README.md#inference) once
to put `a100-trig.npz` in `outputs/`. The runner downloads the checkpoint,
CLIP and SD 1.5 configuration from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/haru_no_sumi/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates images for the
first 100 prompts with seeds 42–141. The CPU detector scores object presence
and reports the mean category accuracy. Both platforms scored 0.06250.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model haru_no_sumi
```
