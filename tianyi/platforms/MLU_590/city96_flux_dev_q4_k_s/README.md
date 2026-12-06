# City96 FLUX.1 Dev Q4_K_S on MLU590

This FLUX.1-dev checkpoint uses GGUF Q4_K_S quantization and runs through ComfyUI.

~~~sh
tianyi/platforms/MLU_590/city96_flux_dev_q4_k_s/run.sh \
  --prompt "a photograph of a wooden chair" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model city96_flux_dev_q4_k_s
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
