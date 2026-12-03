# SVDQuant INT4 FLUX.1-dev

Use Nunchaku 1.0.1 to load the publisher’s two-file SVDQuant INT4 transformer. The BF16 pipeline runs on one A100. The archived run used 768 × 768 images, 20 steps, guidance 3.5 and a CUDA generator. [Quantized transformer](https://huggingface.co/mit-han-lab/svdq-int4-flux.1-dev/tree/0c824f154235c9fbddff83e8c495d833217cd76c) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560) · [Configuration](config.json)

```sh
bash tianyi/models/svdq_int4_flux1_dev/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/svdq_int4_flux1_dev/bench.png
```

GenEval accepted 78/80 single-object images and 18/20 two-object images. Mean category accuracy was **0.9375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model svdq_int4_flux1_dev
```
