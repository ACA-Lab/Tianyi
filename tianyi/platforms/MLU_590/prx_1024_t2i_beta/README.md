# PRX 1024 T2I Beta on MLU590

Photoroom PRX is a text-to-image model with a T5Gemma text encoder. The MLU590 launcher downloads the pinned BF16 checkpoint and uses the A100 settings of 1024 × 1024, 28 flow-matching steps and guidance 5. Rotary embeddings are calculated on CPU and the denoiser runs on MLU. [Model release](https://huggingface.co/Photoroom/prx-1024-t2i-beta/tree/0370504b9a433fbdff814b8fcba9da03bf72a7a3)

## Inference

```sh
tianyi/platforms/MLU_590/prx_1024_t2i_beta/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model prx_1024_t2i_beta
```

GenEval scored 0.94375 on A100 and 0.96875 on MLU590 across 100 prompts.
