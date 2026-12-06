import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def download(source, target, digest):
    if target.is_file():
        verify(target, digest)
        return
    with TemporaryDirectory(dir=target.parent) as directory:
        temporary = Path(directory) / target.name
        with urlopen(source, timeout=60) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        verify(temporary, digest)
        temporary.replace(target)


def prepare(work):
    fixture = json.loads(
        Path(__file__).with_name("fixture.json").read_text(encoding="utf-8")
    )
    work.mkdir(parents=True, exist_ok=True)
    data = work / "verse19"
    labels = work / "genant.csv"
    download(fixture["labels_url"], labels, fixture["labels_sha256"])

    files = {data / name: digest for name, digest in fixture["files"].items()}
    missing = []
    for target, digest in files.items():
        if target.is_file():
            verify(target, digest)
        else:
            missing.append(target)

    if missing:
        archive = work / "dataset-verse19test.zip"
        download(fixture["archive_url"], archive, fixture["archive_sha256"])
        with ZipFile(archive) as dataset, TemporaryDirectory(dir=work) as directory:
            temporary = Path(directory) / "volume.nii.gz"
            for target in missing:
                target.parent.mkdir(parents=True, exist_ok=True)
                member = f"dataset-verse19test/{target.relative_to(data).as_posix()}"
                with dataset.open(member) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output)
                verify(temporary, files[target])
                temporary.replace(target)
    return data, labels, fixture["subjects"]
