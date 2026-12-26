# Krea 2 Registered Outpaint

M002305 uses the Krea 2 Turbo checkpoint, the author's outpaint LoRA at scale 1 and its pinned Apache-2.0 community pipeline. Access to the base model requires accepting the Krea 2 license. [Adapter and pipeline](https://huggingface.co/yijunwang2/krea2-outpaint/tree/89693244a3d284d98083bd03c648e7b141298a65) · [Base model](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7)

Example input · [kitchen-00.jpg](kitchen-00.jpg)

```sh
bash tianyi/models/krea2_outpaint/run.sh \
  --image /workspace/tianyi/models/krea2_outpaint/kitchen-00.jpg \
  --prompt 'Extend the kitchen to either side.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model krea2_outpaint
```

The native helper places the complete source at the top left, retaining its aspect ratio within 512 × 512. The 768 × 512 output composites the placed source with a 32-pixel blend at its border. The one-A100 run used eight steps, guidance 0, a 147,456-pixel reference budget, CPU seeds 42–91 and disabled KV caching.

Run `M002305-edit-08` scored 50 edits. The ImgEdit Judge mean was **2.45/5 = 0.49**, including 11 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
