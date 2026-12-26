# Bad Artist

Bad Artist is a textual-inversion embedding for negative prompts. The launcher downloads the embedding and its Valorant Diffusion base from Hugging Face. [Embedding](https://huggingface.co/nick-x-hacker/bad-artist/tree/e0186f4303e6d2576cf6dc5eeb18a7cc86a159d5) · [Base model](https://huggingface.co/ItsJayQz/Valorant_Diffusion/tree/0e3bc58736c7c0a54d080b5c20f22bf90b9c3d5f)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/bad_artist/run.sh \
  --prompt 'a castle on a hill' --negative-prompt 'sketch by bad-artist' \
  --seed 42 --output /outputs/castle.png
```

The separate GenEval evaluator uses FP16 throughout, 50 PNDM steps, guidance 7.5, clip skip 2, and CPU seeds 42–141 at 512 × 512 on both platforms. The fixed GenEval prompts use an empty negative prompt. With the same scorer, the archived images scored 0.5875 on C500 and 0.59375 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bad_artist
```
