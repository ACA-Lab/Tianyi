# Segmind VegaRT

Generate an image on one A100.

```sh
bash tianyi/models/segmind_vega_rt/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/segmind_vega_rt/bench.png
```

The evaluation fused the VegaRT adapter into the FP16 Segmind Vega checkpoint. It used four LCM steps, guidance 0 and a CPU generator. The base pipeline produced 1024 × 1024 images. [Published adapter](https://huggingface.co/segmind/Segmind-VegaRT/tree/3162e917016cef536fa040ceeeeadd9e09d93e7a) · [Base checkpoint](https://huggingface.co/segmind/Segmind-Vega/tree/7714c4363e5856ff974a4f4b068e8691f26d0b40) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model segmind_vega_rt
```

The archived detector marked 74/80 single-object and 7/20 two-object images correct. The mean category accuracy is **0.6375**. [GenEval protocol](../../../evaluation/geneval/README.md)
