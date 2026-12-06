# QwenImage Rebalance V1 on MLU590

QwenImage Rebalance V1 generates images with the Qwen-Image ComfyUI workflow.

~~~sh
tianyi/platforms/MLU_590/qwen_image_rebalance_v1/run.sh \
  --prompt "a storefront with a sign reading BOOKS" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model qwen_image_rebalance_v1
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
