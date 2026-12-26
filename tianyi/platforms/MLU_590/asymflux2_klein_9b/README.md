# AsymFLUX.2 Klein 9B on MLU590

AsymFLUX.2 uses the undistilled FLUX.2 Klein Base 9B with LakonLab's pixel pipeline and Oklab color transform. The runner downloads the base checkpoint from ModelScope and the adapter from Hugging Face. The BF16 transformer and text encoder run on MLU590. The CPU prepares the original FP64 rotary tables and solves the small UniPC coefficient systems. [Base checkpoint](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-base-9B) · [Adapter](https://huggingface.co/Lakonik/AsymFLUX.2-klein-9B)

```sh
bash tianyi/platforms/MLU_590/asymflux2_klein_9b/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/asymflux2.png
```

GenEval uses 100 prompts at 960 × 1280, with 38 steps, guidance 4, and CPU-seeded noise. The aligned run scored **0.94375** on MLU590 and **0.96875** on A100. [Evaluation protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model asymflux2_klein_9b
```
