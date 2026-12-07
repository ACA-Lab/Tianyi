# T5 v1.1 XXL on MetaX C500

T5 v1.1 XXL is Google's encoder-decoder model pretrained to reconstruct masked spans. Use `<extra_id_0>` to mark the first missing span. The C500 runner downloads the same checkpoint and tokenizer as A100 and uses BF16, one beam, and at most 16 new tokens. [Model and tokenizer](https://huggingface.co/google/t5-v1_1-xxl/tree/3db67ab1af984cf10548a73467f0e5bca2aaaeb2)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. Run this command from the repository root to print the decoded reconstruction. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/t5_v11_xxl/run.sh --text 'The capital of France is <extra_id_0>.'
```

The evaluation masks three adjacent tokens in each of 100 WikiText-103 test rows. Both archived runs reconstructed 33 of 100 spans exactly. The scorer reports exact match and token edit distance and saves the predictions for each test row. [Data and scoring](../../../../evaluation/wikitext_span/README.md)

```sh
python3 -m evaluation.wikitext_span.evaluate_MUXIC500 --model t5_v11_xxl
```
