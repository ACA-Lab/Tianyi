# RSQ Qwen-Image on MetaX C500

The [RSQ adapter](https://huggingface.co/starsfriday/Qwen-Image-NSFW) runs at scale 1 on [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image). The C500 runner streams layers from CPU memory and uses the [A100 sampling settings](../../../models/rsq_qwen_image/config.json) to generate 1024 × 1024 images in BF16 with 50 steps and true CFG 5.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`. The launcher downloads the base model and adapter from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/rsq_qwen_image/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [GenEval evaluation](../../../../evaluation/geneval/README.md) uses the first 100 prompts with seeds 42–141. It averages the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model rsq_qwen_image
```
