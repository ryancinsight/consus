"""Read the exact Rust fixtures through ExifTool without linking Consus."""
import json
import math
import pathlib
import re
import subprocess
import tempfile

source = (pathlib.Path(__file__).resolve().parents[2] /
          "crates/consus-raster/tests/optical/vectors.rs").read_text()
cases = re.findall(r"pub const (\w+): &\[u8\] = &\[(.*?)\];", source, re.S)
assert len(cases) == 4
print("ExifTool", subprocess.check_output(["exiftool", "-ver"], text=True).strip())
with tempfile.TemporaryDirectory() as tmp:
    for case, body in cases:
        t = bytes(map(int, re.findall(r"\d+", body)))
        path = pathlib.Path(tmp, case + ".tif")
        path.write_bytes(t)
        result = subprocess.check_output(["exiftool", "-j", "-n", "-G1", str(path)])
        d, = json.loads(result)
        print(case, d)
        if case.startswith("ROOT"):
            assert d["IFD0:Model"] == "Z12"
            assert "ExifIFD:FocalLength" not in d
            continue
        assert (d["IFD0:Make"], d["IFD0:Model"], d["IFD0:Orientation"]) == ("ABC", "Model Z", 6)
        for key, expected in {
            "FocalLength": 4.53, "FocalLengthIn35mmFormat": 27,
            "FocalPlaneXResolution": 4001/2, "FocalPlaneYResolution": 12001/6,
            "FocalPlaneResolutionUnit": 3,
        }.items():
            assert math.isclose(float(d["ExifIFD:" + key]), expected, rel_tol=1e-9)
