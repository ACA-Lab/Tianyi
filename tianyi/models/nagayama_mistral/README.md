# Nagayama Mistral 7B

The publisher calls this checkpoint `video_generation_model`. Its weights load into `MistralForCausalLM`, a 7.24-billion-parameter text model. The A100 evaluation used FP16. For a raw question, the inference script samples up to 96 tokens at temperature 0.7, top-k 50 and top-p 0.95. [Model and configuration](https://huggingface.co/nagayama0706/video_generation_model/tree/2904f4ddb48cf7e8efb0b9ef520389449bea5b84)

```sh
bash tianyi/models/nagayama_mistral/run.sh --prompt 'What is a large language model?'
```

The checkpoint scored **6.058609866130288 perplexity** over 10,915 target tokens on the frozen WikiText-2 subset. [Data and scoring](../../../evaluation/wikitext2_perplexity/README.md)

```sh
python3 evaluation/wikitext2_perplexity/evaluate.py --model nagayama_mistral
```
