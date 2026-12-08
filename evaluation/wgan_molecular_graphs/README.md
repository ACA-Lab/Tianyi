# Molecular graph validity

```bash
bash scripts/run_a100.sh a100-cu124-tensorflow220 python -m evaluation.wgan_molecular_graphs.evaluate \
    --output-dir /outputs/wgan_molecular_graphs
```

The unconditional generator takes 1,000 deterministic standard-normal latent vectors, sampled with seed 1008 and rendered in batches of 128. The evaluation uses no QM9 rows. A graph contributes to validity when RDKit sanitizes it and it has at least one bond. The A100 report recorded 786 valid graphs out of 1,000, with 562 distinct canonical SMILES among the valid graphs. The evaluator also accepts `--graphs` to score saved generated graphs. [Protocol](protocol.json)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. The C500 SavedModel run also produced 786 valid graphs and 562 distinct
canonical SMILES.

```sh
python3 -m evaluation.wgan_molecular_graphs.evaluate_MUXIC500
```
