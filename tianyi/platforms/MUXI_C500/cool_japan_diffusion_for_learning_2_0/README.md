# Cool Japan Diffusion for Learning 2.0 on MetaX C500

This Cool Japan Diffusion checkpoint generates images from text. Both platforms load the published model in FP16 and generate 512 × 512 images using 50 DDIM steps, guidance scale 7.5, an empty negative prompt, and a CPU generator. C500 uses causal attention for the CLIP text encoder and fixed FP16 blocks for the UNet projections. [Model release](https://huggingface.co/aipicasso/cool-japan-diffusion-for-learning-2-0/tree/5435f9990f8c9cbcd8bc251d58a7677897abf69d) · [Inference settings](../../../models/cool_japan_diffusion_for_learning_2_0/config.json)

## Inference

Use the [shared C500 image](../../../../dockerfiles/README.md). The first run downloads the Hugging Face checkpoint.

```sh
bash tianyi/platforms/MUXI_C500/cool_japan_diffusion_for_learning_2_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cool_japan_diffusion_for_learning_2_0/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cool_japan_diffusion_for_learning_2_0
```

[GenEval](../../../../evaluation/geneval/README.md) averages category accuracy over the first 100 prompts with seeds 42–141.
