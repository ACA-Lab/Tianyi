# Paul Cézanne FLUX LoRA on MLU590

The [Paul Cézanne adapter](https://huggingface.co/openfree/paul-cezanne/tree/07e6bf6eef324ea6474010c43720744239d516de) gives FLUX.1-dev a Cézanne-inspired painting style. The launcher downloads the adapter from Hugging Face and the base from ModelScope. It uses BF16 and model CPU offload, which moves each component to the MLU when called.

## Inference

```sh
bash tianyi/platforms/MLU_590/openfree_flux_paul_cezanne/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Both platforms use 512 × 512 images, 20 FlowMatch Euler steps, guidance 3.5 and a T5 sequence length of 256.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_paul_cezanne
```

GenEval scores the first 100 prompts, one image per prompt. The archived scores were 0.90625 on MLU590 and 0.90000 on A100.
