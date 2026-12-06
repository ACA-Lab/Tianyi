# Cool Japan Diffusion for Learning 2.0 on MetaX C500

This Cool Japan Diffusion checkpoint generates images from text. Both platforms load the published model in FP16 and generate 512 × 512 images using 50 DDIM steps, guidance scale 7.5, an empty negative prompt, and a CPU generator. The C500 launcher uses eager attention in CLIP. [Model release](https://huggingface.co/aipicasso/cool-japan-diffusion-for-learning-2-0/tree/5435f9990f8c9cbcd8bc251d58a7677897abf69d) · [Inference settings](../../../models/cool_japan_diffusion_for_learning_2_0/config.json)

## Inference

Use the [shared C500 image](../../../../dockerfiles/README.md). The first run downloads the Hugging Face checkpoint.

```sh
bash tianyi/platforms/MUXI_C500/cool_japan_diffusion_for_learning_2_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cool_japan_diffusion_for_learning_2_0/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cool_japan_diffusion_for_learning_2_0
```

The same GenEval scorer gave 0.6375 on C500 and 0.6625 on A100 for the 100 archived prompts. The [GenEval guide](../../../../evaluation/geneval/README.md) covers the detector and prompt set.
