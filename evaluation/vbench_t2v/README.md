# VBench text-to-video evaluation

[Dataset selection and metric rationale](../README.md#dataset-and-metric-summaries)

## Reproduce the evaluation

From the repository root, keep the same model and output directory across the two stages. The generation stage starts the model process for the frozen requests. The scoring stage consumes the saved outputs.

```sh
python3 evaluation/vbench_t2v/evaluate.py --model cogvideox_disney_3000 --generate-only
python3 evaluation/vbench_t2v/evaluate.py --model cogvideox_disney_3000 --score-only
```

- Model launcher and inference profile [`run.sh`](../../tianyi/models/cogvideox_disney_3000/run.sh) · `a100-cu124-py310`
- Evaluation and scoring [`evaluate.py`](evaluate.py) · [`_score.py`](_score.py) · `a100-cu117-vbench` scoring profile
- Image versions and runtime dependencies [Docker recipes](../../dockerfiles/README.md) · [Profile configuration](../../scripts/a100_profiles.conf)

The launcher submits each variant as an independent request batch and releases the model process before scoring. Use the model-specific placement recorded by its launcher and config. Record new parallel or resident configurations separately from the archived protocol.

## Archived protocol and outputs

From the repository root, run the complete evaluation with a model directory name.

```bash
python3 evaluation/vbench_t2v/evaluate.py --model cogvideox_disney_3000
```

The launcher generates one video for each of the 15 frozen prompts, with seeds 42 through 56. Each video contributes to the dimensions listed in its original `VBench_full_info.json` annotation. The official VBench 0.1.5 judges receive the English prompt and its auxiliary object, scene, color or style labels. The exported score is the unweighted mean of 16 dimension scores. All 15 videos must decode in full. Outputs are written under `outputs/<model>/vbench-t2v15/`, including per-dimension official results and `vbench_metrics.json`. [VBench](https://github.com/Vchitect/VBench) · [Frozen prompts](fixtures.json)

The judges run in the shared `a100-cu117-vbench` image and retrieve the frozen public judge weights on first use. The text-to-video dimensions also use GRIT with Detectron2 v0.6, UMT, Tag2Text, ViCLIP and BERT. The color metric follows the recorded zero-detection rule: if the official implementation finds no target object in any selected clip, the dimension score is zero by default. EchoShot keeps that score undefined and averages the defined dimensions. [VBench checkpoints](https://huggingface.co/dc-ai/vbench_pretrained_models/tree/d6ddad44430e861088ae49409dac073d04dc7e12) · [BERT checkpoint](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594)

MobileWan uses the archived [50-prompt subset](fixtures50.json), with seeds 42 through 91. Its outputs are written under `outputs/mobilewan/vbench-t2v50/`.

## MetaX C500

[Build the C500 image and select a GPU](../../tianyi/platforms/MUXI_C500/README.md#setup), then run the evaluator from the repository root.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model bernini_r_1_3b
```

Use the model’s recorded frame count and scoring settings for comparisons. See the [model-specific C500 commands and results](MUXI_C500.md).

## MLU590

[Build the MLU590 image](../../dockerfiles/README.md#mlu590-images) and run the [model example](../../tianyi/platforms/MLU_590/bernini_r_1_3b/README.md) from the repository root.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model bernini_r_1_3b
```
