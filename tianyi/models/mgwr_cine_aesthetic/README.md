# Cine Aesthetic

This adapter runs on FLUX.1-dev in BF16 with CPU offload on one A100. The archived run used 512 × 512 images, 20 steps, guidance 3.5 and a CUDA noise generator. [Adapter](https://huggingface.co/mgwr/Cine-Aesthetic/tree/5295cc0ff8bb6f05a2ede74be4750adfaafc10ac)

```sh
bash tianyi/models/mgwr_cine_aesthetic/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/mgwr_cine_aesthetic/bench.png
python3 evaluation/geneval/evaluate.py --model mgwr_cine_aesthetic
```

GenEval accepted 79 of 80 single-object images and 14 of 20 two-object images. The category mean was **0.84375**. [Evaluation](../../../evaluation/geneval)
