# Kandinsky 2.2 Composite on MetaX C500

Kandinsky 2.2 generates an image embedding with a prior and turns it into
a 512 × 512 image with a decoder. Both platforms use the published prior
and decoder weights in FP16, with 25 prior steps at guidance 1 and 50
DDPM decoder steps at guidance 7.5. The C500 MoVQ GroupNorm computes in
FP32 and returns FP16 activations.
[Prior weights](https://huggingface.co/kandinsky-community/kandinsky-2-2-prior/tree/9fc51ad5732afc5d031724219d22e6c42179c5a8) ·
[Decoder weights](https://huggingface.co/kandinsky-community/kandinsky-2-2-decoder/tree/9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3)

From the repository root, run with the shared C500 image. The first run
downloads the prior and decoder from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/kandinsky_2_2_composite/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/kandinsky.png
```

The evaluator uses the same 100 GenEval prompts and CPU seeds 42–141.
Both platforms scored 0.6125.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kandinsky_2_2_composite
```
