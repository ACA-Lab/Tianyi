# Cool Japan Diffusion 2.1.0 on MetaX C500

[Cool Japan Diffusion](https://huggingface.co/aipicasso/cool-japan-diffusion-2-1-0/tree/7701952711bdd0823c159f04bf6ee8a147532442)
is a text-to-image model fine-tuned from Stable Diffusion 2.1.
The C500 runner uses 50 Euler steps, guidance 7.5 and a CPU generator for
512 × 512 images. The CLIP text encoder uses causal attention.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/cool_japan_diffusion_2_1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cool_japan_diffusion_2_1_0/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cool_japan_diffusion_2_1_0
```
