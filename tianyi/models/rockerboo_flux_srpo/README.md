# FLUX.1-dev SRPO

This run uses rockerBOO's Diffusers-format SRPO transformer with the FLUX.1-dev text encoders and VAE. The transformer and FP32 VAE ran on GPU 0, CLIP on GPU 1, and T5 on GPU 2. Generation used 1024 × 1024 images, 28 steps, guidance 3.5, and a CPU generator. [Checkpoint](https://huggingface.co/rockerBOO/flux.1-dev-SRPO/tree/7adc0b0d6cc5e11df02f18cb9f64e6fdd07e3bd8)

```sh
bash tianyi/models/rockerboo_flux_srpo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/rockerboo_flux_srpo/bench.png
python3 evaluation/geneval/evaluate.py --model rockerboo_flux_srpo
```

GenEval accepted 79 of 80 single-object images and 17 of 20 two-object images. Mean category accuracy was **0.91875**. [GenEval protocol](../../../evaluation/geneval/README.md)
