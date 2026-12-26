# RSQ Qwen-Image on MLU590

The RSQ adapter runs at scale 1 on the BF16 Qwen-Image base. It generates 1024 × 1024 images in 50 FlowMatch Euler steps with true CFG 5 and a CPU seed generator. The MLU runtime streams the model weights from CPU memory as layers run. Both checkpoints download from Hugging Face. [Adapter](https://huggingface.co/starsfriday/Qwen-Image-NSFW/tree/f60a04083307110de694ef7cc03fd8bc424382b3) · [Sampling settings](../../../models/rsq_qwen_image/config.json)

```sh
bash tianyi/platforms/MLU_590/rsq_qwen_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/rsq_qwen_image/bench.png
```

The shared 100-prompt GenEval scored **0.9625** on both A100 and MLU590. The MLU entry generates images on the accelerator and scores them on CPU. [GenEval](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model rsq_qwen_image
```
