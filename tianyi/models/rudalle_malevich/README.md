# ruDALL-E Malevich

Malevich uses the v3 autoregressive checkpoint in FP16 and the wavelet VQGAN decoder in FP32 on one A100. It samples with top-k 2048 and top-p 0.99, then decodes to 512 × 512 RGB. The archived prompts are passed directly to the publisher’s sampler. [Checkpoint](https://huggingface.co/ai-forever/rudalle-Malevich/tree/87ef2bc10f02da71b61003aeed15cc6bbc0557cf) · [Author code](https://github.com/ai-forever/ru-dalle/tree/0255cec528ad936f54f79962db9b46429e80dad6)

```sh
bash tianyi/models/rudalle_malevich/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Run `M000039-t2i-44` accepted 4/80 single-object and 0/20 two-object images for a GenEval100 score of **0.025**. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model rudalle_malevich
```
