# SD 1.5 IP-Adapter with a text prior on Ascend 910B

The [Kandinsky prior](https://huggingface.co/kandinsky-community/kandinsky-2-2-prior) turns the prompt into an image embedding for [IP-Adapter](https://huggingface.co/h94/IP-Adapter). The runner downloads the [pinned weights](../../../models/ip_adapter_sd15_text_prior/config.json) and runs 50 DDIM steps at 512 × 512.

```bash
bash tianyi/platforms/Ascend_910B/ip_adapter_sd15_text_prior/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ip_adapter_sd15_text_prior/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model ip_adapter_sd15_text_prior
```
