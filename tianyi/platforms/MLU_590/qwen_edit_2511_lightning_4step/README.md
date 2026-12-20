# Qwen Image Edit 2511 Lightning on MLU590

The [Lightning LoRA](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/tree/d74eba145674fd7e31b949324e148e21e7118abd) adapts [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) for four-step edits. The first run downloads the base model and the V1.0 BF16 adapter from Hugging Face.

## Inference

Save the source photo as `outputs/input.jpg` and run from the repository root.

```bash
bash tianyi/platforms/MLU_590/qwen_edit_2511_lightning_4step/run.sh \
    --image /outputs/input.jpg --prompt 'Make the sky blue' \
    --seed 42 --output /outputs/edited.png
```

The adapter weight and true CFG scale are both 1.0. The CPU generates the initial noise and holds idle layers. The MLU runs the active layers in BF16.

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_2511_lightning_4step
```

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the same 50 image and instruction pairs and seeds 42–91 as the [A100 run](../../../models/qwen_edit_2511_lightning_4step/README.md). The normalized Judge scores were **0.794** on MLU590 and **0.798** on A100.

Results go to `outputs/qwen_edit_2511_lightning_4step/imgedit50-mlu590/metrics.json`.
