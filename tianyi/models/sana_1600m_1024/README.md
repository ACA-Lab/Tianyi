# SANA-1600M 1024px

Generate 1024 × 1024 images on one A100 with the original BF16 denoiser, BF16 Gemma 2 text encoder and FP32 DC-AE. The GenEval run used 20 multistep flow DPM-Solver steps, guidance 4.5 and the publisher's training configuration. Its inference script writes JPEG. The evaluation adapter decodes that JPEG into the final RGB PNG. [Checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_1600M_1024px/tree/d71cbc8e562b01cd77902952fcf8cbb90aa78e3f) · [Native inference](https://github.com/NVlabs/Sana/blob/f9178744c096dcf2a2ea773da183e341bcbeb044/scripts/inference.py)

```sh
bash tianyi/models/sana_1600m_1024/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sana_1600m_1024/bench.png
```

GenEval accepted 27/80 single-object and 3/20 two-object outputs. The category mean was **0.24375** across the frozen 100 prompts with CUDA seeds 42–141. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model sana_1600m_1024
```
