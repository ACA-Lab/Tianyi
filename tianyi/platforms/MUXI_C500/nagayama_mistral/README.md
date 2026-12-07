# Nagayama Mistral 7B on MetaX C500

The publisher lists this checkpoint as `video_generation_model`. It is a Mistral 7B text model that completes raw questions. Both C500 and A100 use FP16 weights and sample up to 96 tokens at temperature 0.7, top-k 50 and top-p 0.95. [Model weights and config](https://huggingface.co/nagayama0706/video_generation_model/tree/2904f4ddb48cf7e8efb0b9ef520389449bea5b84)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/nagayama_mistral/run.sh --prompt 'What is a large language model?'
python3 evaluation/wikitext2_perplexity/evaluate_MUXIC500.py --model nagayama_mistral
```

The evaluation uses 100 raw WikiText-2 test rows and scores 10,915 next-token predictions. Perplexity was **6.058597** on C500 and **6.058610** on A100. [Evaluation](../../../../evaluation/wikitext2_perplexity)
