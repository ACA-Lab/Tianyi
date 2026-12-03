# Simple Vector Flux v2

This adapter runs on FLUX.1-dev in BF16 with CPU offload on one A100. The archived run used 512 × 512 images, 20 steps, guidance 3.5 and a CUDA noise generator. [Adapter](https://huggingface.co/renderartist/simplevectorflux/tree/d3657a8b612a726c234b17ced8cffc052dc6c99a)

```sh
bash tianyi/models/simple_vector_flux/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/simple_vector_flux/bench.png
python3 evaluation/geneval/evaluate.py --model simple_vector_flux
```

GenEval accepted 79 of 80 single-object images and 17 of 20 two-object images. The category mean was **0.91875**. [Evaluation](../../../evaluation/geneval)
