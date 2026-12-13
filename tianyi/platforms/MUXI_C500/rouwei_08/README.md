# RouWei 0.8 on MetaX C500

RouWei generates anime illustrations from text. The [A100 workflow](../../../models/rouwei_08/workflow.json)
uses the [Base FP16 checkpoint](https://huggingface.co/Minthy/RouWei-0.8)
at 1024 × 1024 with 24 Euler ancestral steps, the normal schedule and CFG 6.
The C500 launcher enables A100-compatible random sampling for the ancestral steps.

Run from the repository root with the [shared C500 image](../whitebox_cartoonizer/README.md). The first run
downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/rouwei_08/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/rouwei.png
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The CPU evaluator reports the mean accuracy of the single-object and
two-object groups. RouWei scored 0.79375 on A100 and 0.7625 on C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model rouwei_08
```
