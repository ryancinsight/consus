"""Validate exact upstream JPEGs. Pass an optional persistent fixture directory."""
from pathlib import Path
import hashlib
import os
import subprocess
import sys
import tempfile
import urllib.request

HERE = Path(__file__).resolve().parent
SCEAUX = "openMVG/ImageDataset_SceauxCastle/fde7f5faba555e3c54700477c304488613346a19/images"
ALOE = "opencv/opencv/53d52fcf5008fbf4a577beec21bc67b8e025111a/samples/data"


def corpus(directory):
    directory.mkdir(exist_ok=True, parents=True)
    for line in (HERE / "images.sha256").read_text().splitlines():
        expected, name = line.split()
        path = directory / name
        if not path.exists():
            source = SCEAUX if name.startswith("100_") else ALOE
            url = f"https://raw.githubusercontent.com/{source}/{name}"
            with urllib.request.urlopen(url, timeout=40) as response:
                data = response.read(2_000_000)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected upstream bytes for {name}")
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Fixture mismatch for {name}")
        yield path


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tmp)
        paths = list(corpus(directory))
        subprocess.run([sys.executable, HERE / "entropy.py", paths[8], paths[0],
                        *paths[-2:]], check=True)
        print("file,decode_ns,allocations,reallocations,allocated_bytes", flush=True)
        for path in paths:
            subprocess.run(["cargo", "run", "--quiet", "--release", "--manifest-path",
                            HERE / "Cargo.toml", "--bin", "camera", "--", path],
                           env=dict(os.environ, VERIFY_STRICT="1"), check=True)
