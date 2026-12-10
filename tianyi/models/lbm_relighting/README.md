# LBM Relighting

Jasper AI's Latent Bridge Matching model relights a foreground object from the background of the same composite image. The archived A100 run used BF16, one sampling step and the author's aspect buckets. The model accepts an image alone. ImgEdit50 retains each original instruction for the Judge.

Example input · [composite.jpg](composite.jpg)

```bash
bash tianyi/models/lbm_relighting/run.sh --image /workspace/tianyi/models/lbm_relighting/composite.jpg --output /outputs/relit.png
python3 evaluation/imgedit/evaluate.py --model lbm_relighting
```

The archived score across the 50 ImgEdit requests was **0.464** (2.32 ÷ 5). The author publishes the implementation and checkpoint under CC BY-NC 4.0. [Author source and license](https://github.com/gojasper/LBM/tree/cafebc46a9ac16dcc61691d289cc4676b5c75380) · [Checkpoint](https://huggingface.co/jasperai/LBM_relighting/tree/9bd5091f1768acac248528738c11c064cdc83b9c)
