# Llama 3.2 1B Instruct on MLU590

Llama 3.2 1B Instruct is an instruction-tuned language model. The launcher prints the log likelihood of a continuation.

~~~sh
tianyi/platforms/MLU_590/llama_3_2_1b_instruct/run.sh \
  --prompt "The capital of France is" --continuation " Paris"
python3 evaluation/mmlu/evaluate_MLU590.py --model llama_3_2_1b_instruct
~~~

The evaluation scores multiple-choice MMLU answers using the same model backend.
