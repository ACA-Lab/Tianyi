# Japanese Stable Diffusion

The archived A100 run used rinna’s Japanese T5 tokenizer with lowercase enabled and a 77-token limit, its released CLIP encoder and UNet, and FP32 VAE decoding. It generated 512 × 512 images from the original English GenEval prompts with 50 PNDM steps, guidance scale 7.5 and a seeded CPU generator. Accept the model terms on Hugging Face and log in with `hf auth login` before downloading the checkpoint. [Model release](https://huggingface.co/rinna/japanese-stable-diffusion/tree/b247dcafcb5f6c33aa9e480c113039b701ea4280) · [Generation settings](config.json)

```bash
bash tianyi/models/japanese_stable_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/japanese_stable_diffusion/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.13125**, with 21 of 80 single-object prompts and 0 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model japanese_stable_diffusion
```
