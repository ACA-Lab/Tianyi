# Shuttle Jaguar on MetaX C500

[Shuttle Jaguar](https://huggingface.co/shuttleai/shuttle-jaguar) is a
text-to-image model based on Shuttle 3 Diffusion. The four-step preset
generates a 1024 × 1024 image in BF16 with a 256-token limit. It passes
guidance 3.5 as in the author's example. The model has no guidance embedding.

## Inference

Follow the [C500 setup](../README.md#setup) and run from the repository root.
The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/shuttle_jaguar/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and CPU seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shuttle_jaguar
```
