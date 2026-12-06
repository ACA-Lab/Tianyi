# LLM-jp 3 1.8B on MLU590

LLM-jp 3 1.8B is a Japanese language model. The launcher prints the log likelihood of a continuation.

~~~sh
tianyi/platforms/MLU_590/llm_jp_3_1_8b/run.sh \
  --prompt "日本の首都は" --continuation "東京"
python3 evaluation/mmlu/evaluate_MLU590.py --model llm_jp_3_1_8b
~~~

The evaluation scores multiple-choice MMLU answers using the same model backend.
