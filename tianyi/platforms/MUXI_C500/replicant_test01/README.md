# Replicant Test01 on MetaX C500

Replicant Test01 generates illustrations from text. The first run downloads
the [checkpoint](https://huggingface.co/gsdf/Replicant/tree/a493e7dad4f44017ed03d4d7741abbb7ddef48c3)
and the [Stable Diffusion 2 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2).

## Inference

The [A100 benchmark](../../../models/replicant_test01/config.json) generates
a 512 × 512 image in one pass with 50 PNDM steps, v-prediction and guidance
7.5. The [author's examples](https://huggingface.co/gsdf/Replicant#example)
include a second pass that doubles the resolution. The C500 benchmark uses
the same single pass as A100, with FP16 denoising and FP32 VAE decoding.

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and run from the
repository root.

```sh
bash tianyi/platforms/MUXI_C500/replicant_test01/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/replicant_test01/bench.png
```

## Evaluation

The [GenEval evaluator](../../../../evaluation/geneval/README.md) runs the
first 100 prompts with CPU seeds 42–141 and scores the images on CPU.
In the archived runs, both platforms matched 1 of 80 single-object prompts
and 0 of 20 two-object prompts. The mean of the two accuracies was **0.00625**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model replicant_test01
```
