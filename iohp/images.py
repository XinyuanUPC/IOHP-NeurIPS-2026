import base64
import json
import mimetypes
import os
import uuid
from urllib.request import Request, urlopen
import bpy
import numpy as np


def create_image(prompt, path, reference, size):
    base = os.getenv("IOHP_IMAGE_BASE") or os.environ["IOHP_API_BASE"]
    fields = dict(model=os.environ["IOHP_IMAGE_MODEL"], prompt=prompt, size=size)
    headers = {}
    token = os.getenv("IOHP_IMAGE_KEY")
    if not token and base == os.getenv("IOHP_API_BASE"):
        token = os.getenv("IOHP_API_KEY")
    if token:
        headers["Authorization"] = "Bearer " + token
    if reference:
        boundary = uuid.uuid4().hex
        headers["Content-Type"] = "multipart/form-data; boundary=" + boundary
        parts = [
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
            for k, v in fields.items()
        ]
        mime = mimetypes.guess_type(str(reference))[0]
        parts.extend(
            [
                f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="reference{reference.suffix}"\r\nContent-Type: {mime}\r\n\r\n'.encode(),
                reference.read_bytes(),
                f"\r\n--{boundary}--\r\n".encode(),
            ]
        )
        data = b"".join(parts)
        route = "/images/edits"
    else:
        headers["Content-Type"] = "application/json"
        data = json.dumps(fields).encode()
        route = "/images/generations"
    request = Request(base.rstrip("/") + route, data, headers)
    with urlopen(request, timeout=600) as response:
        encoded = json.load(response)["data"][0]["b64_json"]
    path.write_bytes(base64.b64decode(encoded, validate=True))


def split_image(path, cols, rows, count):
    source = bpy.data.images.load(str(path))
    w, h = source.size
    pixels = np.empty(w * h * 4, dtype=np.float32)
    source.pixels.foreach_get(pixels)
    pixels = pixels.reshape(h, w, 4)
    bpy.data.images.remove(source)
    results = []
    for i in range(count):
        y, x = divmod(i, cols)
        tile = pixels[
            h - (y + 1) * h // rows : h - y * h // rows,
            x * w // cols : (x + 1) * w // cols,
        ]
        image = bpy.data.images.new(
            "Tile", width=tile.shape[1], height=tile.shape[0], alpha=True
        )
        image.pixels.foreach_set(tile.flatten())
        image.scale(1024, 1024)
        output = path.with_name(f"{path.stem}_{i}.png")
        image.filepath_raw = str(output)
        image.file_format = "PNG"
        image.save()
        bpy.data.images.remove(image)
        results.append(output)
    return results


def prepare(root, out, args, meta, index):
    folder = out / "images"
    grids = []
    tiles = {}
    textures = None
    if args.asset_images or args.textures:
        folder.mkdir(exist_ok=True)
    if args.asset_images:
        if not args.trellis_url:
            raise ValueError("--asset-images requires --trellis-url")
        entries = [
            (k, v)
            for k, v in {**meta["large"], **meta["small"]}.items()
            if v not in index
        ]
        template = (root / "prompts/image_generation.txt").read_text(encoding="utf8")
        for start in range(0, len(entries), 9):
            batch = entries[start : start + 9]
            grid = folder / f"grid_{start//9}.png"
            prompt = template.replace(
                "[Furniture List]", json.dumps(batch, ensure_ascii=False)
            )
            create_image(prompt, grid, args.reference, "1024x1024")
            grids.append(grid)
            tiles.update(
                zip([k for k, v in batch], split_image(grid, 3, 3, len(batch)))
            )
    if args.textures:
        prompt = (root / "prompts/wall_floor_texture.txt").read_text(encoding="utf8")
        pair = folder / "surfaces.png"
        create_image(
            prompt
            + "\n"
            + json.dumps(dict(scene=meta, mode=args.textures), ensure_ascii=False),
            pair,
            args.reference,
            "1536x1024",
        )
        textures = (*split_image(pair, 2, 1, 2), args.textures)
    return tiles, grids, textures
