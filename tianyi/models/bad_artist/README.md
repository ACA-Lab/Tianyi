# Bad Artist

Bad Artist is a textual-inversion embedding for negative prompts. The launcher downloads the embedding and the Valorant Diffusion base used in the archived A100 run. [Embedding](https://huggingface.co/nick-x-hacker/bad-artist/tree/e0186f4303e6d2576cf6dc5eeb18a7cc86a159d5) · [Base model](https://huggingface.co/ItsJayQz/Valorant_Diffusion/tree/0e3bc58736c7c0a54d080b5c20f22bf90b9c3d5f)

```sh
bash tianyi/models/bad_artist/run.sh --prompt 'a castle on a hill' --negative-prompt 'sketch by bad-artist' --output /outputs/bad_artist/castle.png
```

```sh
python3 evaluation/geneval/evaluate.py --model bad_artist
```

The archived GenEval100 run scored **0.59375**. It used one A100, FP16 weights, 50 PNDM steps, clip skip 2, guidance 7.5 and CPU seeds 42–141 at 512 × 512. The benchmark uses an empty negative prompt, so the score measures prompt adherence with the base settings. [GenEval protocol](../../../evaluation/geneval/README.md)
