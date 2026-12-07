# nuScenes mini next-frame token likelihood

The test uses all overlapping 20-frame windows from the front camera in `scene-0103` and `scene-0916`, the two official mini validation scenes. The evaluator streams the original nuScenes archive and keeps the 467 selected JPEGs. The fixture preserves scene order, timestamps and file hashes. The dataset is available for noncommercial research under the nuScenes terms. [Dataset](https://www.nuscenes.org/nuscenes) · [Official split](https://github.com/nutonomy/nuscenes-devkit/blob/b40adc467b919192899405d9b77871afee8efa07/python-sdk/nuscenes/utils/splits.py) · [Frames](frames.jsonl)

```sh
python3 evaluation/nuscenes_commavq/evaluate.py --model commavq_gpt2m
```

The A100 preprocessing used an offset of 29 pixels to the left for its center crop before bilinear resizing to 256 × 128. The upstream video utility applies the offset vertically. This evaluator preserves the horizontal offset used to produce the scored images.

Each of the 429 windows contributes 129 next-frame tokens. The scorer runs one window at a time on one A100, saves per-window cross-entropy and reports mean negative log-likelihood in nats/token. Taking its exponential gives perplexity **9.475969**.

On C500, set `MUXI_RENDER_DEVICE` and run the same nuScenes mini windows with the shared image. Results are written to `outputs/commavq_gpt2m/muxic500`. [C500 inference](../../tianyi/platforms/MUXI_C500/commavq_gpt2m/README.md)

```sh
python3 -m evaluation.nuscenes_commavq.evaluate_MUXIC500
```
