"""Fetch missing AME inputs and verify their SHA-256 digests before use."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent.parent
BASE = "https://www-nds.iaea.org/amdc"
SOURCES = {
    "data/mass16.txt": f"{BASE}/ame2016/mass16.txt",
    "data/mass_1.mas20.txt": f"{BASE}/ame2020/mass_1.mas20.txt",
}


def main() -> None:
    for line in (ROOT / "checksums" / "inputs.sha256").read_text().splitlines():
        expected, name = line.split()
        destination = ROOT / name
        if destination.is_file():
            if sha256(destination.read_bytes()).hexdigest() != expected:
                raise SystemExit(f"Checksum mismatch for {name}. Move the existing file aside to download a fresh copy.")
        else:
            request = Request(SOURCES[name], headers={"User-Agent": "hqnn-nuclear-binding/1.0 (academic reproducibility)"})
            with urlopen(request, timeout=60) as response:
                payload = response.read()
            if sha256(payload).hexdigest() != expected:
                raise SystemExit(f"The data returned by {SOURCES[name]} differ from the study input.")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
                temporary.write(payload)
            Path(temporary.name).replace(destination)
        print(f"{name}: OK")


if __name__ == "__main__":
    main()
