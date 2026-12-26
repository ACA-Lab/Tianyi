# Nunchaku 0.3.1 FLUX.1-dev on MLU590

This text-to-image model uses the Nunchaku 0.3.1 SVDQuant INT4 FLUX.1-dev checkpoint. The MLU implementation shares the W4A4 and AWQ layers with FLUX.1 Fill and preserves the 0.3.1 run's residual arithmetic. Both platforms generate 768 × 768 images with 28 steps and guidance 3.5. The launcher uses the shared MLU590 image and fetches the packed weights from Hugging Face and the base components from ModelScope. [Checkpoint](https://huggingface.co/mit-han-lab/svdq-int4-flux.1-dev/tree/0c824f154235c9fbddff83e8c495d833217cd76c) · [Settings and base files](../../../models/nunchaku_031_flux1_dev/config.json)

```bash
bash tianyi/platforms/MLU_590/nunchaku_031_flux1_dev/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

The 100-prompt GenEval archive scored **0.86875** on MLU590 and **0.91250** on A100. The evaluation generates images on MLU590 and runs the archived CPU detector. [GenEval protocol](../../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model nunchaku_031_flux1_dev
```
