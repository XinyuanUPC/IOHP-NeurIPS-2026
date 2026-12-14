import base64, mimetypes
from .schema import validate_scene
import json
import os
from urllib.request import Request, urlopen


# The authors used a local API. This API adapter has not been tested against a live model service.
def complete(instructions, payload, images=()):
    content = json.dumps(payload, ensure_ascii=False)
    if images:
        content = [dict(type="text", text=content)]
        for p in images:
            mime = mimetypes.guess_type(str(p))[0]
            if mime not in ("image/png", "image/jpeg", "image/webp"):
                raise ValueError("Expected PNG, JPEG or WebP")
            url = f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()
            content.append(dict(type="image_url", image_url=dict(url=url)))
    base = os.environ["IOHP_API_BASE"].rstrip("/")
    model = os.environ["IOHP_MODEL"]
    headers = {"Content-Type": "application/json"}
    token = os.getenv("IOHP_API_KEY")
    if token:
        headers["Authorization"] = "Bearer " + token
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": content},
        ],
        "response_format": {"type": "json_object"},
    }
    request = Request(base + "/chat/completions", json.dumps(body).encode(), headers)
    with urlopen(request, timeout=300) as response:
        message = json.load(response)["choices"][0]["message"]["content"]
    result = json.loads(message)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object from " + model)
    return result


def run_stage(root, out, stage, payload, images=()):
    prompt = (root / "prompts" / (stage + ".txt")).read_text(encoding="utf8")
    prompt += "\n\nJSON serialization and runtime constraints\n" + (
        root / "prompts/format" / (stage + ".txt")
    ).read_text(encoding="utf8")
    obj = complete(prompt, payload, images)
    name = "parser" if stage == "scene_parser" else "planner"
    if name == "parser":
        obj["request"] = payload["request"]
        obj.setdefault("seed", 0)
        obj.setdefault("small", {})
        obj.setdefault("counts", {})
        if not obj["large"] or len(obj["room"]) != 3 or min(obj["room"]) <= 0:
            raise ValueError("Invalid room or missing furniture")
        if obj["large"].keys() & obj["small"].keys():
            raise ValueError("Asset keys must be unique")
        validate_scene(obj, payload)
    elif not obj["Pr"]:
        raise ValueError("Missing furniture or candidate layouts")
    (out / (name + ".json")).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return obj
