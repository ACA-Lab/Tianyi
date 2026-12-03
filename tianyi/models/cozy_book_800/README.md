# Cozy Book 800

This adapter runs on FLUX.1-dev in BF16 with CPU offload on one A100. The archived run used 512 × 512 images, 20 steps, guidance 3.5 and a CUDA noise generator. [Adapter](https://huggingface.co/fffiloni/cozy-book-800/tree/be4fb6f9f9c1b8c8e0a933c94aaddad803a735de)

```sh
bash tianyi/models/cozy_book_800/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cozy_book_800/bench.png
python3 evaluation/geneval/evaluate.py --model cozy_book_800
```

GenEval accepted 73 of 80 single-object images and 10 of 20 two-object images. The category mean was **0.70625**. [Evaluation](../../../evaluation/geneval)
