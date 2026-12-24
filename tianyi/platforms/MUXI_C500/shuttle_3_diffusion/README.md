# Shuttle 3 Diffusion on MetaX C500

[Shuttle 3 Diffusion](https://huggingface.co/shuttleai/shuttle-3-diffusion)
is a text-to-image model based on FLUX. The C500 runner follows the author's
four-step example at 1024 × 1024. It loads the model in BF16 and uses a
CPU generator, guidance 3.5 and a 256-token limit.
C500 scales attention scores inside the matrix multiplication. Each block
of 512 queries attends to all text and image tokens.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads the
[checkpoint](config.json) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/shuttle_3_diffusion/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. It scores the images on CPU and writes the images and
scores to `outputs/shuttle_3_diffusion/geneval100_muxic500/`.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shuttle_3_diffusion
```
