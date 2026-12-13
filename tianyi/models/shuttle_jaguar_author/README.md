# Shuttle Jaguar on A100

[Shuttle Jaguar](https://huggingface.co/shuttleai/shuttle-jaguar/tree/33e7e758b248720802c1b479a2931e525a3eb3f5) is a text-to-image model based on Shuttle 3 Diffusion.
This entry follows the author's four-step Diffusers example.
The [50-step benchmark](../shuttle_jaguar/README.md) uses the original A100 settings.

## Inference

The first run downloads the pinned checkpoint from Hugging Face.
The [shared settings](config.json) use BF16, 1024 × 1024 images and a 256-token
limit. The example passes guidance 3.5. This checkpoint has no guidance
embedding, so the transformer ignores that value.

```sh
bash tianyi/models/shuttle_jaguar_author/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) scores one image for each of
the first 100 prompts. Both platforms draw initial noise on the CPU with
seeds 42–141.

```sh
python3 evaluation/geneval/evaluate.py --model shuttle_jaguar_author
```
