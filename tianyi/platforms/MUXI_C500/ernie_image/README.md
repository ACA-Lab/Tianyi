# ERNIE Image on MetaX C500

ERNIE Image expands each prompt with a language model before generating
an image. The [shared loader](../../../models/ernie_image_pipeline.py)
downloads the [Baidu checkpoint](https://huggingface.co/baidu/ERNIE-Image/tree/5346b31d68c9c23758ba56ef8be5e9dc174c7f99)
and balances the model across two cards with a 35 GiB limit per card.
The text encoder, prompt enhancer and transformer run in BF16. The VAE
decodes in FP32.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICES` to the two allocated render nodes, separated by a comma.
The runner generates a 1024 × 1024 image in 50 FlowMatch Euler steps
with guidance 4. The prompt enhancer and latent generator use the same seed.

```sh
bash tianyi/platforms/MUXI_C500/ernie_image/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141. The evaluator reports the mean of single-object and
two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ernie_image
```
