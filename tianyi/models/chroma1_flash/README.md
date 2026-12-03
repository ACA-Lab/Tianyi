# Chroma1 Flash

The FP16 transformer and tiled VAE run on the first A100 and the T5 encoder runs on the second. The archived run generated 512 × 512 images in 50 steps with guidance 7.5, FlowMatch Euler shift 1 and a CPU generator. [Published weights](https://huggingface.co/lodestones/Chroma1-Flash/tree/093c4f63b60507234aa53a073f1f9f565b3f4336) · [Sampling settings](config.json)

```sh
bash tianyi/models/chroma1_flash/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/chroma1_flash/bench.png
```

GenEval accepted 53/80 single-object and 4/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.43125**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model chroma1_flash
```
