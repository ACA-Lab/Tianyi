# T5Gemma 2B-2B UL2 IT on MetaX C500

T5Gemma is an instruction-tuned encoder-decoder model. The inference command returns the conditional log-likelihood of a continuation. Accept Google's download terms and set `HF_TOKEN` before the first run. [Hugging Face checkpoint](https://huggingface.co/google/t5gemma-2b-2b-ul2-it/tree/6a196a58ce2786cd139a1217a85d1f7b9984e330)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/t5gemma_2b_ul2_it/run.sh --prompt 'What is the capital of France?' --continuation ' Paris'
```

The five-shot MMLU evaluation uses the checkpoint's chat template, BF16, a context limit of 8,192 tokens, and batches of four. C500 answered 8,116 of the 14,042 questions correctly. A100 answered 8,216. [Dataset and evaluation](../../../../evaluation/mmlu/README.md)

```sh
python3 -m evaluation.mmlu.evaluate_MUXIC500 --model t5gemma_2b_ul2_it
```
