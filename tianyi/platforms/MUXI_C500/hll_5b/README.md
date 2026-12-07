# HLL-5b

HLL-5b is a Stable Diffusion 1.x checkpoint for generating illustrations from text. C500 and A100 use the same checkpoint and CLIP text encoder, with FP16 inference, 20 PNDM steps, guidance 7.5, and 512×512 output. [Published checkpoint](https://huggingface.co/CluelessC/hll-test/tree/36e5fcab88c60f92abf73d83e66456a4d8a488f0/old)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the model and tokenizer from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/hll_5b/run.sh \
  --prompt "Anime illustration of a woman in a blue coat in a garden" \
  --seed 42 --output /outputs/hll-5b.png
```

The separate GenEval entry generates and scores the first 100 prompts. The archived overall scores were 0.61875 on C500 and 0.64375 on A100. [Dataset and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hll_5b
```
