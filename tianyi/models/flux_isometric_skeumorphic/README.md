# FLUX Isometric Skeumorphic 3D

This adapter runs on FLUX.1-dev in BF16 with CPU offload on one A100. The archived run used 512 × 512 images, 20 steps, guidance 3.5 and a CUDA noise generator. [Adapter](https://huggingface.co/multimodalart/isometric-skeumorphic-3d-bnb/tree/cfd680f711c022aeaab22abd34fee5554e6976f5)

```sh
bash tianyi/models/flux_isometric_skeumorphic/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_isometric_skeumorphic/bench.png
python3 evaluation/geneval/evaluate.py --model flux_isometric_skeumorphic
```

GenEval accepted 79 of 80 single-object images and 17 of 20 two-object images. The category mean was **0.91875**. [Evaluation](../../../evaluation/geneval)
