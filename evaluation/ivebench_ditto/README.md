# Ditto temporal-flicker diagnostic

```sh
scripts/run_a100.sh a100-cu124-ditto python -m evaluation.ivebench_ditto.evaluate
```

The evaluator downloads three IVEBench Short source clips and reproduces the archived 73-frame inputs. It uses the global Ditto adapter for two style edits and one color edit with seeds 42, 43 and 67. [Dataset](https://huggingface.co/datasets/Coraxor/IVEBench/tree/1e6cb655c0a537f6093edcf18e2607fb03e76734)

The archived mean is **0.9844445039487741**. This three-clip diagnostic measures adjacent-frame pixel stability. Outputs and per-video scores are written to `outputs/ditto-ivebench/`. [Temporal-flickering formula](https://github.com/RyanChenYN/IVEBench/blob/2dcf8900ee65197f43854c76f61c66a32bb8dbfc/metrics/quality/temporal_flickering.py)

## MetaX C500

Follow the [Ditto setup](../../tianyi/platforms/MUXI_C500/ditto/README.md#inference)
and run the three edits on one card.

```sh
bash tianyi/platforms/MUXI_C500/ditto/run.sh --evaluate
```

The evaluator uses the same 73-frame inputs, prompts and seeds as A100.
It writes the edited clips and `metrics.json` to `outputs/ditto-ivebench/`.
The mean measures temporal stability only. It does not assess whether
the edits follow the instructions.
