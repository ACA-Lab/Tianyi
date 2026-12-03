# Nunchaku 0.3.1 FLUX.1-dev

Run the indexed Nunchaku 0.3.1 CUDA engine with the external SVDQuant INT4 FLUX.1-dev checkpoint. The archived engine consumed 2,584 packed tensors and 20 unquantized parameter tensors. Its CLIP, T5 and VAE components were loaded in BF16 on one A100. The archived run used 768 × 768 images, 28 steps, guidance 3.5 and a CUDA generator. [Engine](https://huggingface.co/mit-han-lab/nunchaku/tree/7b947cd837b77d136df364bf5095da954bf14b57) · [Quantized transformer](https://huggingface.co/mit-han-lab/svdq-int4-flux.1-dev/tree/0c824f154235c9fbddff83e8c495d833217cd76c) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560) · [Configuration](config.json)

```sh
bash tianyi/models/nunchaku_031_flux1_dev/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nunchaku_031_flux1_dev/bench.png
```

GenEval accepted 78/80 single-object images and 17/20 two-object images. Mean category accuracy was **0.9125**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model nunchaku_031_flux1_dev
```
