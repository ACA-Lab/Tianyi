# Picasso Diffusion 1.1 on MetaX C500

[Picasso Diffusion 1.1](https://huggingface.co/aipicasso/picasso-diffusion-1-1) generates 512 × 512 images from text. The C500 launcher uses the [A100 preset](../../../models/picasso_diffusion_1_1/config.json) with the bundled FP16 VAE, 20 PNDM steps, guidance 7.5 and a fixed negative prompt.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads the model from Hugging Face.

~~~sh
bash tianyi/platforms/MUXI_C500/picasso_diffusion_1_1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/picasso_diffusion_1_1/bench.png
~~~

C500 applies an explicit causal mask in CLIP and uses a 23-bit phase approximation for the initial noise draw.

## Evaluation

The [GenEval evaluator](../../../../evaluation/geneval/README.md) generates one image per prompt with seeds 42 through 141.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model picasso_diffusion_1_1
~~~
