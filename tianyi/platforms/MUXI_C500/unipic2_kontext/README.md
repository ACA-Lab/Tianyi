# UniPic-2 Kontext on MetaX C500

[UniPic-2](https://github.com/SkyworkAI/UniPic) edits a photograph from a text instruction using an SD3.5 Medium Kontext transformer. The C500 runner uses PyTorch attention and shares the A100 pipeline, negative prompt and sampling settings. It runs 50 FlowMatch Euler steps in BF16 with guidance 3.5.

## Inference

Build the shared image from the repository root, select a card and put a photograph in `outputs/garden.jpg`. The runner downloads the [Skywork checkpoint](https://huggingface.co/Skywork/UniPic2-SD3.5M-Kontext-2B) on first use.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/unipic2_kontext/run.sh \
  --image /outputs/garden.jpg --prompt 'Turn this garden into a watercolor painting.' \
  --seed 42 --output /outputs/watercolor.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model unipic2_kontext
```

The [50-image ImgEdit evaluation](../../../../evaluation/imgedit/README.md) scored **0.724** on C500 and **0.694** on A100.
