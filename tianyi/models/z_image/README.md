# Z-Image

Load the complete undistilled BF16 Z-Image pipeline from the author’s repository. Sampling runs directly on one A100 with CFG normalization disabled. The benchmark used 720 × 1280 images, 50 steps, guidance 4 and a CUDA generator. [Model](https://huggingface.co/Tongyi-MAI/Z-Image/tree/04cc4abb7c5069926f75c9bfde9ef43d49423021) · [Configuration](config.json)

```sh
bash tianyi/models/z_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image/bench.png
```

GenEval accepted 80/80 single-object images and 19/20 two-object images. Mean category accuracy was **0.975**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model z_image
```
