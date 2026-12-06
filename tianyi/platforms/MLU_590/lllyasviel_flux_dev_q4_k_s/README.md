# FLUX.1 Dev Q4_K_S Mirror on MLU590

This is the lllyasviel mirror of the GGUF Q4_K_S FLUX.1-dev checkpoint.

~~~sh
tianyi/platforms/MLU_590/lllyasviel_flux_dev_q4_k_s/run.sh \
  --prompt "a photo of a wooden bench" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model lllyasviel_flux_dev_q4_k_s
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
