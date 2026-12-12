# PRX 1024 T2I Beta on MetaX C500

PRX encodes the prompt with T5Gemma and decodes the generated latents with a VAE.
The [A100 loader](../../../models/prx_1024_t2i_beta/infer.py) downloads the
[Photoroom weights](https://huggingface.co/Photoroom/prx-1024-t2i-beta/tree/0370504b9a433fbdff814b8fcba9da03bf72a7a3) on first use.
C500 keeps all three components in BF16 on the card.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card.
The runner generates a 1024 × 1024 image in 28 FlowMatch Euler steps
with a shift of 3.0 and guidance of 5.0.

```sh
bash tianyi/platforms/MUXI_C500/prx_1024_t2i_beta/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141 on the card. The evaluator reports the mean of single-object and
two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prx_1024_t2i_beta
```
