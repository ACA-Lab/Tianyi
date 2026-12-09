# Krea 2 M87 on MetaX C500

M87 is a style adapter for Krea 2 Turbo. The runner prepends `--preview, ` to each
prompt and uses the DiffSynth loader with LoRA alpha 0.8. It generates 1024 × 1024
images in BF16 with eight steps, guidance 1.0, scheduler shift 1.15 and a CPU
random generator. The C500 image uses PyTorch math SDPA for Krea 2 attention.

Accept the Turbo terms on Hugging Face and set `HF_TOKEN`. The runner downloads
the base, adapter and VAE from Hugging Face and the Qwen text encoder from ModelScope.
[M87 weights](https://huggingface.co/mgwr/M87/tree/4bce600ed864c17aef59b019073e0a5e24359c2d) ·
[Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo) ·
[Qwen3-VL text encoder](https://modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct)

```sh
bash tianyi/platforms/MUXI_C500/krea_2_m87/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Run the [GenEval evaluation](../../../../evaluation/geneval/) on the same 100
prompts and seeds 42–141 as A100. The accepted scores were 0.9625 on C500 and
0.96875 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_m87
```
