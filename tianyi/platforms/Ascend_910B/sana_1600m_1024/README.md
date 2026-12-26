# SANA-1600M 1024px on Ascend 910B

The runner downloads [SANA](https://huggingface.co/Efficient-Large-Model/Sana_1600M_1024px), [Gemma 2](https://huggingface.co/Efficient-Large-Model/gemma-2-2b-it) and [DC-AE](https://huggingface.co/mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers). It uses 20 Flow DPM-Solver steps with guidance 4.5.

```bash
bash tianyi/platforms/Ascend_910B/sana_1600m_1024/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sana_1600m_1024/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model sana_1600m_1024
```
