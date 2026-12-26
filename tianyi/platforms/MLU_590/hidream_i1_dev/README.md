# HiDream-I1-Dev on MLU590

HiDream-I1-Dev is a text-to-image model with four text encoders. Two MLU590 cards split the BF16 denoiser, and the third runs the text encoders one at a time with model CPU offload. The shared configuration uses 1024 × 1024 pixels, 28 FlowMatch LCM steps and guidance 0. [Checkpoint](https://modelscope.cn/models/HiDream-ai/HiDream-I1-Dev) · [Configuration](../../../models/hidream_i1_dev/config.json)

Accept the Llama 3.1 8B Instruct terms on Hugging Face and export an authorized `HF_TOKEN`. Use `MLU_CARDS` to select three available cards in ascending order.

```sh
MLU_CARDS=0,1,2 bash tianyi/platforms/MLU_590/hidream_i1_dev/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_i1_dev/bench.png
```

Both platforms scored **1.0** on the 100-prompt GenEval evaluation. The command generates images on MLU590 and scores them on CPU.

```sh
MLU_CARDS=0,1,2 python3 evaluation/geneval/evaluate_MLU590.py --model hidream_i1_dev
```
