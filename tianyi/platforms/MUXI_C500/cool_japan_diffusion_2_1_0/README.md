# Cool Japan Diffusion 2.1.0 on MetaX C500

[Cool Japan Diffusion](https://huggingface.co/aipicasso/cool-japan-diffusion-2-1-0/tree/7701952711bdd0823c159f04bf6ee8a147532442)
is a text-to-image model fine-tuned from Stable Diffusion 2.1.
The runner uses the [A100 sampling settings](../../../models/cool_japan_diffusion_2_1_0/config.json)
to generate 512 × 512 images in FP16 with 25 PNDM steps and guidance 7.
On C500, it reproduces the initial noise with Philox and uses causal
attention in the CLIP text encoder.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/cool_japan_diffusion_2_1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cool_japan_diffusion_2_1_0/bench.png
```

## Evaluation

Run the same 100 prompts and seeds as the [A100 GenEval run](../../../models/cool_japan_diffusion_2_1_0/README.md).

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cool_japan_diffusion_2_1_0
```

The accepted C500 score is 0.43125. The A100 score is 0.45. Follow the [GenEval setup](../../../../evaluation/geneval/README.md) for the prompt set and detector weights.
