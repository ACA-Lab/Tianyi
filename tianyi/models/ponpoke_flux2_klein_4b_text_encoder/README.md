# Ponpoke FLUX.2-klein-4B Text Encoder

Hugging Face requires accepting the encoder’s access conditions and signing in with the cache mounted by the launcher. The benchmark used the author’s BF16 Qwen3 encoder and tokenizer with the native Klein transformer and VAE, all on one A100. The archived run used 1024 × 1024 images, 4 steps, guidance 1 and a CUDA generator. [Text encoder](https://huggingface.co/ponpoke/flux2-klein-4b-uncensored-text-encoder/tree/633217e588e4c0bc76619052e05d3ce0e057cd83) · [Klein base](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294) · [Configuration](config.json)

```sh
bash tianyi/models/ponpoke_flux2_klein_4b_text_encoder/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ponpoke_flux2_klein_4b_text_encoder/bench.png
```

GenEval accepted 80/80 single-object images and 18/20 two-object images. Mean category accuracy was **0.95**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model ponpoke_flux2_klein_4b_text_encoder
```
