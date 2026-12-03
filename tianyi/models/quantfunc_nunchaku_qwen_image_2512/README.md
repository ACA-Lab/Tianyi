# QuantFunc Nunchaku Qwen-Image-2512 Best Quality INT4

Run the Nunchaku INT4 transformer with the BF16 Qwen components and model CPU offload on one A100. Its rotary embeddings use the actual text sequence length. The negative prompt is a single space. The archived run used 1664 × 928 images, 50 steps, true CFG 4 and a CPU generator. [Transformer](https://huggingface.co/QuantFunc/Nunchaku-Qwen-Image-2512/tree/f83063730037351fdb02f1d4b91f0d66aed47659) · [Base](https://huggingface.co/Qwen/Qwen-Image-2512/tree/25468b98e3276ca6700de15c6628e51b7de54a26) · [Configuration](config.json)

```sh
bash tianyi/models/quantfunc_nunchaku_qwen_image_2512/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/quantfunc_nunchaku_qwen_image_2512/bench.png
```

GenEval accepted 80/80 single-object images and 20/20 two-object images. Mean category accuracy was **1**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model quantfunc_nunchaku_qwen_image_2512
```
