# Chroma1 HD on MLU590

Chroma1 HD is the high-resolution text-to-image checkpoint in the Chroma1 family.

~~~sh
tianyi/platforms/MLU_590/chroma1_hd/run.sh \
  --prompt "a lighthouse under a clear sky" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model chroma1_hd
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
