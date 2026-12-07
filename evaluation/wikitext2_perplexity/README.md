# WikiText-2 raw perplexity

Use the first 100 nonempty rows in test order, preserving the original text and whitespace. Tokenize each row separately and append the tokens for one newline. A single beginning-of-sequence token starts the stream. [WikiText-2 raw test split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)

Advance 512 tokens per window, with up to 1,024 input tokens. Score each target exactly once, including newline tokens. The evaluator writes each row’s summed negative log likelihood and the exponential of the corpus mean loss. The reported perplexity covers these 100 rows.

For MetaX C500, set `MUXI_RENDER_DEVICE` to the allocated render node and run the shared scorer:

```sh
python3 evaluation/wikitext2_perplexity/evaluate_MUXIC500.py --model nagayama_mistral
```
