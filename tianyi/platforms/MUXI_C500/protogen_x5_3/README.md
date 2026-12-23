# Protogen x5.3 on MetaX C500

[Protogen x5.3](https://huggingface.co/darkstorm2150/Protogen_x5.3_Official_Release/tree/9c70c6edf4ed07460b9d6859d42340c3b9c22a83)
is a Stable Diffusion 1.5 checkpoint for text-to-image generation.

## Inference

Build the [shared C500 image](../README.md#setup)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/protogen_x5_3/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/protogen_x5_3/sample.png
```

The runner uses the bundled VAE, 25 DPM-Solver++ steps and guidance 7.5
at 512 × 512. It runs in FP16 with CPU-seeded noise and the author’s negative prompt.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model protogen_x5_3
```
