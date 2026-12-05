"""Restore the fixed 100 reference images from the public IMDB 2.0 archive."""

import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from urllib.request import urlopen

URL = "https://ibdc.dbt.gov.in/ibia/media/data/IBDCI_100004/IBIA/IBIAP_1000000044/MAMOS_1000000050/IMDB_V2.tar.gz"
CONVERTER = Path("/opt/tianyi/imdb2/dicom_to_png.py")


def mammography_references(output, work):
    manifest = json.loads(
        Path(__file__).with_name("imdb_v2_selection.json").read_text()
    )
    pending = {row["archive_member"]: row["sha256"] for row in manifest}
    dicoms = work / "dicoms"
    dicoms.mkdir()

    with (
        urlopen(URL, timeout=180) as response,
        tarfile.open(fileobj=response, mode="r|gz") as archive,
    ):
        for member in archive:
            if member.name in pending:
                data = archive.extractfile(member).read()
                if hashlib.sha256(data).hexdigest() != pending.pop(member.name):
                    raise ValueError(f"Reference DICOM changed: {member.name}")
                (dicoms / Path(member.name).name).write_bytes(data)
                if not pending:
                    break
    if pending:
        raise ValueError(f"Missing {len(pending)} frozen DICOM files")

    subprocess.run(
        [
            sys.executable,
            CONVERTER,
            "--input",
            dicoms,
            "--output",
            output,
            "--img-size",
            "512",
            "--provenance-csv",
            work / "conversion.csv",
        ],
        check=True,
    )
    return len(list(output.glob("*.png")))
