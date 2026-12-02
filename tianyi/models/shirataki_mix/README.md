# ShiratakiMix

Generate a single image on an A100.

```sh
bash tianyi/models/shirataki_mix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shirataki_mix/bench.png
```

The original validation command selected Euler ancestral. The full evaluation reset the sampler to PNDM according to the model index and recorded that sampler before generation. The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 25 steps, guidance scale 7.5, PNDMScheduler and a CUDA random generator for 512 × 512 images. [Published model](https://huggingface.co/Vsukiyaki/ShiratakiMix/tree/f79593d5456cfab34e3550f630fd65ead8687bcf) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model shirataki_mix
```

The archived results give 71/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.56875**. [GenEval protocol](../../../evaluation/geneval/README.md)
