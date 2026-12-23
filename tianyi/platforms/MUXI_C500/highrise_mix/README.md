# HighRiseMixV2 on MetaX C500

[HighRiseMixV2](https://huggingface.co/0RisingStar0/HighRiseMixV2) is a Stable
Diffusion 1.5 text-to-image checkpoint. The C500 runner uses the same FP16
weights and CPU-seeded noise as A100. It generates 512 × 768 images with
25 DPM++ 2M Karras steps and guidance 9.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run
downloads the checkpoint, CLIP encoder and tokenizer from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/highrise_mix/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The overall score averages the single-object and two-object
success rates.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model highrise_mix
```
