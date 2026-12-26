# SVDQuant INT4 FLUX.1 Fill on MLU590

MIT HAN Lab’s [SVDQuant INT4 checkpoint](https://huggingface.co/mit-han-lab/svdq-int4-flux.1-fill-dev/tree/e331143be73c40573ae227a4fac14105a3dfd6c7) compresses the FLUX.1 Fill transformer. The first run downloads the transformer from Hugging Face and the [base components](https://modelscope.cn/models/black-forest-labs/FLUX.1-Fill-dev) from ModelScope.

## Inference

Example input · [castle.jpg](../../../models/mit_svdq_int4_flux_fill/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/mit_svdq_int4_flux_fill/run.sh \
  --image /workspace/tianyi/models/mit_svdq_int4_flux_fill/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edit.png
```

The runner covers the whole photo with a white mask. It generates a 1024 × 1024 image in 20 steps with guidance 30 and a 512-token limit.

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model mit_svdq_int4_flux_fill
```

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the same 50 image and instruction pairs and seeds 42–91 as the [A100 run](../../../models/mit_svdq_int4_flux_fill/README.md). The normalized Judge scores were **0.466** on MLU590 and **0.454** on A100.

Results go to `outputs/mit_svdq_int4_flux_fill/imgedit50-mlu590/metrics.json`.
