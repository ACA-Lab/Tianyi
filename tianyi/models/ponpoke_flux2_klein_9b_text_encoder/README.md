# Ponpoke FLUX.2-klein-9B Text Encoder

Hugging Face requires accepting the [text encoder access conditions](https://huggingface.co/ponpoke/flux2-klein-9b-uncensored-text-encoder) and signing in with the cache mounted by the launcher. The author’s native BF16 Qwen3 causal language model and tokenizer replace the base text encoder and tokenizer. The run uses sequential CPU offload and a 22% CUDA allocator limit on one A100. The archived run used 1024 × 1024 images, 4 steps, guidance 1 and a CUDA generator. [Text encoder](https://huggingface.co/ponpoke/flux2-klein-9b-uncensored-text-encoder/tree/fba36e796aac081246708dd30392a401ba44922e) · [Klein base](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-9B/files?Revision=429fffab3014811a56c21359f408a155e0bda9e1) · [Configuration](config.json)

```sh
bash tianyi/models/ponpoke_flux2_klein_9b_text_encoder/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ponpoke_flux2_klein_9b_text_encoder/bench.png
```

GenEval accepted 79/80 single-object images and 19/20 two-object images. Mean category accuracy was **0.96875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model ponpoke_flux2_klein_9b_text_encoder
```
