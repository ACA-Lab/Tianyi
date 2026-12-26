# Kandinsky 2.2 Prior on MetaX C500

The [prior](https://huggingface.co/kandinsky-community/kandinsky-2-2-prior)
maps a text prompt to a CLIP image embedding. The
[decoder](https://huggingface.co/kandinsky-community/kandinsky-2-2-decoder)
turns that embedding into a 512 × 512 image. The C500 runner uses the
[A100 weights and settings](../../../models/kandinsky_2_2_prior/config.json)
and runs the final MoVQ decode on CPU in FP16.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to your card's render node. Run from the
repository root. The first run downloads both checkpoints from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/kandinsky_2_2_prior/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image
for each of the first 100 prompts using CPU seeds 42–141. The prior uses
50 steps at guidance 7.5 and the decoder uses 100 steps at guidance 4.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kandinsky_2_2_prior
```
