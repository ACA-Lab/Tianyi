# Krea 2 Raw LoRAs on MetaX C500

[Krea2Raw LoRAs](https://huggingface.co/pmczip/Krea2Raw_Loras) is a
collection of adapters for [Krea 2 Raw](https://huggingface.co/krea/Krea-2-Raw).
The runner loads `A_J_Lee_4j133_PMv1a_Krea2raw.safetensors` at strength 0.8,
matching the file selected for the A100 evaluation.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference)
and [select a C500](../README.md#setup).
Accept the Krea 2 Raw terms on Hugging Face and set `HF_TOKEN`.
The first run downloads the base model, adapter and Qwen-Image VAE from
Hugging Face and the [Qwen3-VL encoder](https://modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct)
from ModelScope. DiffSynth generates a 512 × 512 image in BF16 with
28 steps and guidance 4.

```sh
bash tianyi/platforms/MUXI_C500/krea_2_raw_loras/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts and CPU seeds 42–141. The evaluator scores one image per prompt
on the selected card.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_raw_loras
```
