# Spatially Feasible 3D Indoor Scene Generation via Interaction-Oriented Human Proxy

**NeurIPS 2026**

Xinyuan Chen, Mingwen Shao\*, Qiao Zhang, Qinglin Zhan, Xiang Lv, Boyuan Yang, Jixuan Shi, Lingzhuang Meng, Chang Liu, Shanshan Song, Ling Jian

\* Corresponding author

**IOHP** uses articulated human proxies to optimize indoor layouts for reach, visibility, and movement.

## Project status

**Completed**

- Model API integration for scene parsing and interaction planning.
- Asset retrieval and a TRELLIS.2 service interface for asset generation.
- Layout optimization with seated interaction units, walking clearance, and visibility constraints.
- Blender scene export, rendering, and five [IOHP templates](templates/).

**Not yet complete**

- Quantitative evaluation and benchmark scripts.
- Improve code logic, enhance algorithm stability, and adapt to cutting-edge LLM.

We made minor adjustments to the code logic to accommodate GPT 6.2 and later versions.

## Setup

Install Blender 5.1.1 and add `blender` to your PATH. IOHP uses Blender’s bundled Python and NumPy.

**Model API**

Set `IOHP_API_BASE` to the API base URL including the version prefix, `IOHP_MODEL` to the model ID, and `IOHP_API_KEY` if authentication is required. The endpoint must support Chat Completions with JSON object output.

**Asset retrieval**

Pass `--catalog <path>` for a JSON catalog mapping labels to lists of asset records. Each record requires a `file` path relative to the catalog. Optional fields are `scale` for conversion to meters and `rotation` for X rotation and clockwise yaw in degrees. Use `--front <path>` for a trusted 3D-FRONT pickle index containing `label_search_index` and `jid_to_mesh_path`.

**Asset generation**

Set up TRELLIS.2 in [trellis2/](trellis2/) and pass the worker base URL with `--trellis-url`. The worker accepts `input_text` at `POST /generate` and returns a GLB or a `job_id` with HTTP 202. For queued jobs, `GET /job/{id}` returns HTTP 202 while processing and a GLB when ready. When both sources are enabled, exact catalog matches take priority.

## Usage

Run from the repository root. Choose one input and at least one asset source.

```text
blender -b --factory-startup --python-exit-code 1 -P main.py -- <input> <asset sources> [--out <directory>] [--no-render]
```

- `--prompt "<description>"` parses the scene and plans interactions using the model API.
- `--input <directory>` reuses saved `parser.json` and `planner.json` without calling the model.
- `--out` sets the output directory. The default is `result/`.
- `--no-render` skips image rendering.

Open `scene.blend` and enable the IOHP collection to inspect the proxies. Object transforms and proxy poses are stored in `layout.json`.

We recommend adding requirements for the number of furniture items and room size to the input to obtain a better scenario.
