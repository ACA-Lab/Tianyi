# BitDance-14B-64x on MetaX C500

BitDance-14B-64x (M001850) combines a text-conditioned autoregressive model with a binary diffusion sampler. The C500 launcher uses the shared A100 pipeline, with 50 sampling steps at guidance 7.5, BF16 autocast and 1024 × 1024 output. It uses the FlashAttention extension included with the MetaX runtime. [Publisher’s weights](https://huggingface.co/shallowdream204/BitDance-14B-64x/tree/dd8b9f1b141a775e70f52011a87b2bcc1e32b75d)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and run inference or the 100-prompt GenEval test.

```sh
bash tianyi/platforms/MUXI_C500/bitdance_14b_64x/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bitdance_14b_64x
```

C500 and A100 each scored **0.975** with the same 100 prompts, seeds 42–141 and the same CPU scorer. [GenEval dataset and scoring](../../../../evaluation/geneval/README.md)
