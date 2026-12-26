# NextStep-1-Large on MetaX C500

[NextStep-1-Large](https://huggingface.co/stepfun-ai/NextStep-1-Large) generates
images one continuous token at a time. The C500 entry reuses the
[A100 configuration](../../../models/nextstep_1_large/config.json) and loads
the model and VAE in BF16. Each 512 × 512 image uses 28 flow steps per token
with constant guidance 7.5 and the publisher's positive and negative prompts.

## Inference

Build the shared image and select one card using the
[C500 setup](../whitebox_cartoonizer/README.md). Run from the repository root.
The first run downloads the model, VAE and pipeline from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/nextstep_1_large/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nextstep_1_large
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The pipeline seeds its random number generators for each
prompt. The detector runs on CPU after generation.
