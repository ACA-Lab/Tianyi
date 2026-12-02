# Japanese Stable Diffusion XL

Accept the model license and authenticate with Hugging Face before downloading the checkpoint. [Model access and terms](https://huggingface.co/stabilityai/japanese-stable-diffusion-xl/tree/5291a0a7a26e5a20fed74ec37104e5519b77eb2a)

Generate an image on one A100.

```sh
bash tianyi/models/japanese_stable_diffusion_xl/run.sh --prompt 'ベンチの写真' --seed 42 --output outputs/japanese_stable_diffusion_xl/bench.png
```

The run used the author's Japanese tokenizer, CLIP text encoder and null encoder. It generated 512 × 512 images with 50 PNDM steps, guidance 7.5 and a CPU random generator. The UNet and text encoder ran in FP16, with FP32 VAE decoding. [Author pipeline](https://huggingface.co/stabilityai/japanese-stable-diffusion-xl/blob/5291a0a7a26e5a20fed74ec37104e5519b77eb2a/pipeline_japanese_stable_diffusion_xl.py) · [Sampling parameters](config.json)

Run the full 100-prompt GenEval evaluation using the original English prompts.

```sh
python3 evaluation/geneval/evaluate.py --model japanese_stable_diffusion_xl
```

The archived detector marked 40/80 single-object and 1/20 two-object images correct. The mean category accuracy is **0.275**. [GenEval protocol](../../../evaluation/geneval/README.md)
