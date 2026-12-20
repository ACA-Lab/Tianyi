# SANA-1600M 1024px on MLU590

[SANA-1600M](https://huggingface.co/Efficient-Large-Model/Sana_1600M_1024px/tree/d71cbc8e562b01cd77902952fcf8cbb90aa78e3f) generates 1024 × 1024 images from text. The launcher downloads the [same three checkpoints as A100](../../../models/sana_1600m_1024/config.json) from Hugging Face and converts the denoiser weights in memory. Gemma 2 and the denoiser run in BF16 on one MLU590. DC-AE decodes in FP32.

## Inference

If the shared cache is empty, build the math tables once on an A100 with PyTorch 2.6.0+cu124. Share the resulting `$HF_HOME/tianyi` directory with the MLU host. The tables reproduce rounding in the initial noise, the text encoder and the timestep embeddings.

```sh
python3 -m scripts.build_mlu590_sincos
python3 -m tianyi.platforms.MLU_590.wan13b_causvid_musubi.tables
python3 -m tianyi.platforms.MLU_590.ernie_image_q4_k_m.tables
python3 -m tianyi.platforms.MLU_590.sana_1600m_1024.tables
```

Run from the repository root on the MLU host. The [native flow sampler](https://github.com/NVlabs/Sana/blob/f9178744c096dcf2a2ea773da183e341bcbeb044/diffusion/model/dpm_solver.py) uses 20 DPM-Solver++ steps, guidance 4.5 and flow shift 3. As on A100, the runner decodes the sampler's JPEG before saving the RGB PNG.

```sh
bash tianyi/platforms/MLU_590/sana_1600m_1024/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/sana_1600m_1024/bench.png
```

## GenEval

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sana_1600m_1024
```

The [GenEval](../../../../evaluation/geneval) detector runs on MLU590. With seeds 42–141, MLU590 passed 28/80 single-object and 3/20 two-object prompts. The category mean was **0.25**, compared with **0.24375** on A100.
