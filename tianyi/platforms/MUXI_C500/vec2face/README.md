# Vec2Face on MetaX C500

Vec2Face generates a 112 × 112 portrait from a 512-dimensional identity vector. The runner uses the same FP32 generator and identity-vector normalization as the A100 runner. It downloads the published generator checkpoint on first use. [Author code](https://github.com/HaiyuWu/Vec2Face/tree/9d9fa8c50bab4562560ff78f4cbb8a738701d616) · [Hugging Face weights](https://huggingface.co/BooBooWu/Vec2Face/tree/2f27572ba82be5e4df0e9bf84fbd124ba30cec8a/weights)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. Use `--count` to generate multiple portraits with consecutive seeds. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/vec2face/run.sh --seed 42 --output-dir /outputs/vec2face
```

The evaluation generates 100 portraits from seeds 42–141 and scores them against the same 96 Wikimedia Commons portraits used by the A100 run. [Reference portraits](../../../../evaluation/commons_portraits/README.md)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model vec2face
```

The C500 replay gave Clean-FID **222.691672** and KID **0.159437**. The archived C500 scores were **222.568036** and **0.159399**.
