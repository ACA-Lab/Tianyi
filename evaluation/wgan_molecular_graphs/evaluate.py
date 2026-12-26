"""Evaluate RDKit validity on 1,000 fixed latent vectors."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase

ATOMS = ("C", "N", "O", "F")
BONDS = (
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
)


def canonical_smiles(atom_ids, bond_ids):
    molecule = Chem.RWMol()
    indices = {
        index: molecule.AddAtom(Chem.Atom(ATOMS[atom]))
        for index, atom in enumerate(atom_ids)
        if atom < len(ATOMS)
    }
    for left, right in combinations(indices, 2):
        bond = bond_ids[left, right]
        if bond < len(BONDS):
            molecule.AddBond(indices[left], indices[right], BONDS[bond])

    if not molecule.GetNumBonds():
        return None
    if Chem.SanitizeMol(molecule, catchErrors=True) == Chem.SanitizeFlags.SANITIZE_NONE:
        return Chem.MolToSmiles(molecule, canonical=True)
    return None


def score(atom_ids, bond_ids, output):
    valid = []
    nonempty_graphs = 0
    upper = np.triu_indices(atom_ids.shape[1], k=1)
    with rdBase.BlockLogs(), (output / "per_sample.jsonl").open("w") as rows:
        for index, (atoms, bonds) in enumerate(zip(atom_ids, bond_ids, strict=True)):
            nonempty = bool(
                (atoms < len(ATOMS)).any() and (bonds[upper] < len(BONDS)).any()
            )
            nonempty_graphs += nonempty
            smiles = canonical_smiles(atoms, bonds)
            if smiles is not None:
                valid.append(smiles)
            row = {
                "sample": index,
                "atom_type_indices": atoms.tolist(),
                "bond_type_matrix": bonds.tolist(),
                "nonempty": nonempty,
                "rdkit_valid": smiles is not None,
                "canonical_smiles": smiles,
            }
            rows.write(json.dumps(row) + "\n")

    distinct = len(set(valid))
    count = len(atom_ids)
    return {
        "sample_count": count,
        "nonempty_graphs": nonempty_graphs,
        "rdkit_valid_graphs": len(valid),
        "validity_rate": len(valid) / count,
        "unique_valid_graphs": distinct,
        "uniqueness_among_valid": distinct / len(valid) if valid else 0.0,
    }


def main(generate_graphs=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--graphs", type=Path, help="Score previously generated graphs")
    args = parser.parse_args()

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    if args.graphs:
        with np.load(args.graphs) as graphs:
            atom_ids, bond_ids = graphs["atom_ids"], graphs["bond_ids"]
        if len(atom_ids) != protocol["sample_count"]:
            raise ValueError(f"Expected {protocol['sample_count']} generated graphs")
    else:
        if generate_graphs is None:
            from tianyi.models.wgan_molecular_graphs.infer import generate

            generate_graphs = generate
        rng = np.random.RandomState(protocol["seed"])
        shape = (protocol["sample_count"], protocol["latent_size"])
        latents = rng.normal(size=shape).astype(np.float32)
        np.save(output / "latents.npy", latents)
        atom_ids, bond_ids = generate_graphs(latents, protocol["batch_size"])
        np.savez_compressed(output / "graphs.npz", atom_ids=atom_ids, bond_ids=bond_ids)

    result = json.dumps(score(atom_ids, bond_ids, output), indent=2)
    (output / "summary.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
