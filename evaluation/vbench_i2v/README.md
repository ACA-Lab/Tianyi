# VBench image-to-video evaluation on A100

[Dataset selection and metric rationale](../README.md#dataset-and-metric-summaries)

## Reproduce the evaluation

From the repository root, keep the same model and output directory across the two stages. The generation stage starts the model process for the frozen requests. The scoring stage consumes the saved outputs.

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx23_distilled_diffusers_i2v --generate-only
python3 evaluation/vbench_i2v/evaluate.py --model ltx23_distilled_diffusers_i2v --score-only
```

- Model launcher and inference profile [`run.sh`](../../tianyi/models/ltx23_distilled_diffusers_i2v/run.sh) · `a100-cu124-diffusers038-tr581`
- Evaluation and scoring [`evaluate.py`](evaluate.py) · [`_score.py`](_score.py) · `a100-cu117-vbench` scoring profile
- Image versions and runtime dependencies [Docker recipes](../../dockerfiles/README.md) · [Profile configuration](../../scripts/a100_profiles.conf)

The distilled LTX runner loads the pipeline once. Its recorded configuration uses sequential CPU offload. The benchmark keeps that placement for reproduction. A resident or model-parallel run requires a separate device plan and measured output equivalence before replacing that configuration.

## Archived protocol and outputs

From the repository root, generate and evaluate the frozen 15 image-conditioned videos with one A100.

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx_audio_reactive
```

The launcher downloads the official 1:1 condition images, runs the model once for each of the 15 requests, then decodes every frame. The official VBench 0.1.5 judges use each prompt's annotated dimensions. The final metric is the arithmetic mean of the ten dimension scores. The raw judge outputs are in `outputs/ltx_audio_reactive/vbench-i2v15/vbench/vbench_i2v_eval_results.json`, and the summary is in `vbench_metrics.json` one directory above. [VBench-I2V](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench2_beta_i2v)

For the archived Cosmos Predict2 Video2World proxy, the launcher still submits all 15 requests. The scorer requires the documented native refusal and evaluates the 14 generated clips. The summary lists the refused fixture and the sample count for each dimension.

The `a100-cu117-vbench` evaluator uses Python 3.10, PyTorch 2.0.1 with CUDA 11.7, DreamSim 0.2.1, DINO ViT-B/16, and CoTracker2. The first evaluation fetches the selected weights into the Hugging Face cache. The mirror contains the same weights used by the individual judges, including the five DreamSim ensemble files. CoTracker is supplied under its upstream non-commercial terms. [Frozen judge weights](https://huggingface.co/dc-ai/vbench_pretrained_models/tree/d6ddad44430e861088ae49409dac073d04dc7e12) · [DreamSim](https://github.com/ssundaram21/dreamsim/releases/tag/v0.2.0-checkpoints) · [CoTracker license](https://github.com/facebookresearch/co-tracker/blob/82e02e8029753ad4ef13cf06be7f4fc5facdda4d/LICENSE.md)

The archived A100 run for `ltx_audio_reactive` decoded all 15 videos and scored **0.7867098641173498**. Each row below is the archived aggregate from the official judge. VBench evaluates the subjects, backgrounds, and camera prompts on different subsets.

| Dimension | Videos | Score |
| --- | ---: | ---: |
| I2V subject | 5 | 0.943199 |
| I2V background | 5 | 0.939078 |
| Camera motion | 5 | 0.400000 |
| Subject consistency | 5 | 0.900228 |
| Background consistency | 5 | 0.929834 |
| Aesthetic quality | 10 | 0.532620 |
| Imaging quality | 10 | 0.675959 |
| Temporal flickering | 10 | 0.960247 |
| Motion smoothness | 5 | 0.985934 |
| Dynamic degree | 5 | 0.600000 |

## MetaX C500

[Build the C500 image and select a GPU](../../tianyi/platforms/MUXI_C500/README.md#setup), then run the evaluator from the repository root.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model vace_wan21_1_3b_preview
```

The model README specifies the conditioning images and number of GPUs. See the [model-specific C500 commands and results](MUXI_C500.md).

## MLU590

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_vace_14b
```

Build the [MLU590 image](../../dockerfiles/README.md#mlu590-images) before running. The same 15 fixtures are scored on MLU and saved under `outputs/<model>/vbench-i2v15-mlu590/`.
