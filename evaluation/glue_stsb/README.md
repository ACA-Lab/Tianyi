# GLUE STS-B

```bash
python3 -m evaluation.glue_stsb.evaluate --model pig_encoder
```

The evaluator downloads the frozen [GLUE STS-B validation split](https://huggingface.co/datasets/nyu-mll/glue) and scores all 1,500 sentence pairs. Each sentence is encoded independently with seed `42 + idx`. Cosine similarity of the mean-pooled vectors is compared with the dataset labels using Spearman (primary) and Pearson correlation. Outputs are `predictions.csv` and `metrics.json`.

For Pig Encoder, the archived score is 0.2579255498832958 Spearman and 0.2235665994990303 Pearson. This measures sentence similarity and is an exploratory probe of the conditioning encoder.

On C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. Both launchers use the same checkpoint, per-sentence seed and scoring code. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.glue_stsb.evaluate_MUXIC500 --model pig_encoder
```
