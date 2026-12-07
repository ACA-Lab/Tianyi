# STS-B 100-pair subset

```bash
python3 -m evaluation.glue_stsb100.evaluate --model xlabs_xflux_text_encoders
```

The evaluator downloads the original [GLUE STS-B ZIP](https://dl.fbaipublicfiles.com/glue/data/STS-B.zip) and samples 50 labeled development pairs from each of the PASCAL VOC image descriptions (`images`) and SNLI (`track5.en-en`) sources with seed `20261118`. It encodes one pair at a time, then scores the cosine similarity of the mean-pooled, normalized embeddings against the gold scores. The primary metric is Spearman correlation.

The archived run used CPU BF16 on the A100 host and scored 0.67741547042624 Spearman and 0.6721324561426264 Pearson. These scores apply to this subset and measure sentence similarity, a proxy for the text encoder. See the dataset license bundled with STS-B and the source papers by Rashtchian et al. (2010) and Bowman et al. (2015).

On C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. The C500 launcher applies the same BF16 checkpoint, paired tokenization with a 128-token limit, pooling and correlation metrics. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.glue_stsb100.evaluate_MUXIC500 --model xlabs_xflux_text_encoders
```
