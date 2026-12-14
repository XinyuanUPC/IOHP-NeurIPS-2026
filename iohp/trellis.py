import hashlib
import json
import struct
import time
from urllib.parse import quote
from urllib.request import Request, urlopen


def generate(base, text, folder):
    base = base.rstrip("/")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (hashlib.sha256(text.encode()).hexdigest() + ".glb")
    if path.is_file():
        return path
    request = Request(
        base + "/generate",
        json.dumps({"input_text": text}).encode(),
        {"Content-Type": "application/json"},
    )
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        with urlopen(request, timeout=90) as response:
            if response.status == 200:
                data = response.read()
                if len(data) < 20 or struct.unpack("<4sII", data[:12]) != (
                    b"glTF",
                    2,
                    len(data),
                ):
                    raise ValueError("Invalid TRELLIS.2 GLB response")
                temp = path.with_suffix(".part")
                temp.write_bytes(data)
                temp.replace(path)
                return path
            if response.status != 202:
                raise RuntimeError(f"TRELLIS.2 returned HTTP {response.status}")
            if request.get_method() == "POST":
                job = str(json.load(response)["job_id"])
                request = Request(base + "/job/" + quote(job, safe=""))
        time.sleep(2)
    raise TimeoutError("TRELLIS.2 job timed out")
