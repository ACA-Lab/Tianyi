# Vishu the Cat on MetaX C500

[Vishu the Cat](https://huggingface.co/Apocalypse-19/Vishu-the-Cat) is a
DreamBooth fine-tune of Stable Diffusion 2.1 Base. Start a prompt with
`a photo of vishu cat` to depict the cat from the training photos.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
the checkpoint from Hugging Face. The [configuration](config.json) uses
50 PNDM steps, guidance 7.5 and 512 × 512 output. C500 runs the pipeline
in FP16 with eager CLIP attention. A CPU generator supplies the initial noise.

```sh
bash tianyi/platforms/MUXI_C500/vishu_the_cat/run.sh \
  --prompt 'a photo of vishu cat by a window' --seed 42 --output /outputs/vishu.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. Mean category accuracy was **0.71250** on C500
and **0.74375** on [A100 with the same 50-step settings](../../../../evaluation/geneval/MUXI_C500.md#vishu-the-cat-on-a100).

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model vishu_the_cat
```
