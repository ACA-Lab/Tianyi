# The Point Flux on MetaX C500

The Point Flux is a style LoRA for FLUX.1-dev. C500 reuses the A100
inference code, with FP16 sampling and FP32 VAE decoding.
GenEval uses 1024 × 1024 output, 28 FlowMatch Euler steps, guidance 3.5
and a CPU generator.
[Published checkpoint](https://huggingface.co/alvdansen/the-point-flux/tree/e37a513324a1f8921e70ee3474080173b26a8cc5)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/the_point_flux/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/the_point_flux/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.80625** and A100 scored **0.81875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model the_point_flux
```
