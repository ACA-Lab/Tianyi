"""Compute corpus-level WER and retain each LibriSpeech reference and transcription."""

import argparse
import json
import re
import shutil
import tarfile
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.hub import download_url_to_file, get_dir

URL = "https://openslr.elda.org/resources/12/test-clean.tar.gz"
SHA256 = "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23"


def utterances(archive, dest):
    references = {}
    audio = []
    with tarfile.open(archive, "r|gz") as dataset:
        for member in dataset:
            if not member.isfile():
                continue
            name = Path(member.name).name
            if name.endswith(".trans.txt"):
                for line in dataset.extractfile(member):
                    uid, text = line.decode().strip().split(" ", 1)
                    references[uid] = text
            elif name.endswith(".flac"):
                path = dest / name
                with path.open("wb") as file:
                    shutil.copyfileobj(dataset.extractfile(member), file)
                audio.append(path)
    if len(references) != 2620 or len(audio) != 2620:
        raise ValueError("Expected all 2,620 test-clean utterances and transcripts")
    for path in sorted(audio):
        yield path, references[path.stem]


def words(text):
    text = re.sub(r"[^a-z0-9'\s]", " ", text.lower())
    return re.sub(r"(?<![a-z0-9])'|'(?![a-z0-9])", " ", text).split()


def edit_counts(reference, hypothesis):
    # Prefer substitutions, then deletions, then insertions when alignments tie.
    previous = [(0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, word in enumerate(reference, 1):
        current = [(0, i, 0)]
        for j, guess in enumerate(hypothesis, 1):
            sub, delete, insert = previous[j - 1]
            if word == guess:
                counts = (sub, delete, insert)
            else:
                s1, d1, i1 = previous[j]
                s2, d2, i2 = current[-1]
                counts = min(
                    (sub + 1, delete, insert),
                    (s1, d1 + 1, i1),
                    (s2, d2, i2 + 1),
                    key=sum,
                )
            current.append(counts)
        previous = current
    return previous[-1]


def main(model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    archive = Path(get_dir()) / "datasets" / "librispeech-test-clean.tar.gz"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(URL, str(archive), hash_prefix=SHA256)
    torch.set_num_threads(4)
    inference = import_module(f"{model_package}.{args.model}.infer")
    processor, model = inference.load()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    substitutions = deletions = insertions = word_count = 0
    with (
        TemporaryDirectory(dir=args.output_dir) as tmp,
        (args.output_dir / "predictions.jsonl").open("w") as out,
    ):
        for path, reference in utterances(archive, Path(tmp)):
            hypothesis = inference.transcribe(processor, model, path)
            ref = words(reference)
            sub, delete, insert = edit_counts(ref, words(hypothesis))
            row = {
                "utterance_id": path.stem,
                "reference": reference,
                "hypothesis": hypothesis,
                "substitutions": sub,
                "deletions": delete,
                "insertions": insert,
                "reference_words": len(ref),
            }
            out.write(json.dumps(row) + "\n")
            substitutions += sub
            deletions += delete
            insertions += insert
            word_count += len(ref)
    metrics = {
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "reference_words": word_count,
        "wer": (substitutions + deletions + insertions) / word_count,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
