# LaikaDream v1

[LaikaDream](https://huggingface.co/laikastudio/laikadream-v1/tree/9716a4fc4b3b02e1b7f7616ec43c0bbdf5836e6c)
generates 128 × 128 dog images from Gaussian noise. The launcher downloads
the generator and checkpoint from Hugging Face.

## Inference

```bash
bash tianyi/models/laikadream_v1/run.sh --seed 42 --output-dir /outputs/laikadream_v1
```

## Evaluation

The [distribution test](../../../evaluation/laikadream_distribution/README.md)
compares 100 generated images with 35 public dog photos using FID and KID.

```bash
python3 -m evaluation.laikadream_distribution.evaluate
```
