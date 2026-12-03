# SANA-1600M 512px

Generate 512 × 512 images on one A100 with the original FP16 denoiser, BF16 Gemma 2 text encoder and FP32 DC-AE. The GenEval run used 20 multistep flow DPM-Solver steps, guidance 4.5 and the publisher's training configuration. Its inference script writes JPEG. The evaluation adapter decodes that JPEG into the final RGB PNG. [Checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_1600M_512px/tree/64023c8cac29e2f8a6eeac9f9ae3087015f63e20) · [Native inference](https://github.com/NVlabs/Sana/blob/f9178744c096dcf2a2ea773da183e341bcbeb044/scripts/inference.py)

```sh
bash tianyi/models/sana_1600m_512/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sana_1600m_512/bench.png
```

GenEval accepted 79/80 single-object and 18/20 two-object outputs. The category mean was **0.94375** across the frozen 100 prompts with CUDA seeds 42–141. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model sana_1600m_512
```
