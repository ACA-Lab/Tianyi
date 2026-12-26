# Shuttle Jaguar on MLU590

[Shuttle Jaguar](https://huggingface.co/shuttleai/shuttle-jaguar/tree/33e7e758b248720802c1b479a2931e525a3eb3f5) is a text-to-image model based on Shuttle 3 Diffusion.
This entry follows the author's four-step Diffusers example.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads the pinned checkpoint from Hugging Face.
The [shared settings](../../../models/shuttle_jaguar_author/config.json) use BF16, 1024 × 1024 images and a 256-token
limit. The example passes guidance 3.5. This checkpoint has no guidance
embedding, so the transformer ignores that value.

```sh
bash tianyi/platforms/MLU_590/shuttle_jaguar_author/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores one image for each of
the first 100 prompts. Both platforms draw initial noise on the CPU with
seeds 42–141.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model shuttle_jaguar_author
```
