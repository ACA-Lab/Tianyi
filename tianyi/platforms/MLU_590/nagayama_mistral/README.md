# Nagayama Mistral 7B on MLU590

The publisher's `video_generation_model` checkpoint loads as a Mistral
7B language model. It completes raw questions in FP16 with up to 96
new tokens.
[Checkpoint](https://huggingface.co/nagayama0706/video_generation_model/tree/2904f4ddb48cf7e8efb0b9ef520389449bea5b84)

## Inference

```sh
bash tianyi/platforms/MLU_590/nagayama_mistral/run.sh --prompt "What is a large language model?"
```

## Evaluation

```sh
python3 evaluation/wikitext2_perplexity/evaluate_MLU590.py --model nagayama_mistral
```

The evaluator scores next-token perplexity on the first 100 nonempty
WikiText-2 raw test rows, with a 1,024-token window and a stride of 512.
[Evaluation protocol](../../../../evaluation/wikitext2_perplexity/README.md)
