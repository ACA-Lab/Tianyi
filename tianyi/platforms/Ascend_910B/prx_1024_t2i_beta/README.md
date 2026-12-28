# PRX 1024 T2I Beta on Ascend 910B

The first run downloads [Photoroom PRX](https://huggingface.co/Photoroom/prx-1024-t2i-beta). It generates a 1024 × 1024 image in 28 steps with guidance 5.

```bash
bash tianyi/platforms/Ascend_910B/prx_1024_t2i_beta/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Evaluate the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model prx_1024_t2i_beta
```
