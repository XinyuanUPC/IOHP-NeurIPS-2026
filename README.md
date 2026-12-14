# Spatially Feasible 3D Indoor Scene Generation via Interaction-Oriented Human Proxy

[**NeurIPS 2026**](https://neurips.cc/virtual/2026/poster/151858) 

Xinyuan Chen<sup>1</sup>, Mingwen Shao<sup>2,1*</sup>, Qiao Zhang<sup>1</sup>, Qinglin Zhan<sup>1</sup>, Xiang Lv<sup>1</sup>, Boyuan Yang<sup>2,3</sup>, Jixuan Shi<sup>2,3</sup>, Lingzhuang Meng<sup>4</sup>, Chang Liu<sup>5</sup>, Shanshan Song<sup>1</sup>, Ling Jian<sup>1</sup>

<sup>1</sup>Shandong Key Laboratory of Intelligent Oil & Gas Industrial Software, Qingdao Institute of Software, College of Computer Science and Technology, China University of Petroleum (East China), Qingdao, China  
<sup>2</sup>Artificial Intelligence Research Institute, Shenzhen University of Advanced Technology, Shenzhen, China  
<sup>3</sup>Southern University of Science and Technology, Shenzhen, China  
<sup>4</sup>College of Information Science and Technology, Qingdao University of Science and Technology, Qingdao, China  
<sup>5</sup>College of Computer Science, Fudan University, Shanghai, China  

<sup>*</sup>Corresponding author

**IOHP** uses articulated human proxies to optimize indoor layouts for reach, visibility, and movement.

## Project Status

- [x] Model API integration for scene parsing and interaction planning.
- [x] Asset retrieval and TRELLIS.2 integration for asset generation.
- [x] Layout optimization with seated interaction units, walking clearance, and visibility constraints.
- [x] Blender scene export, rendering, and five [IOHP templates](templates/).
- [ ] Quantitative evaluation and benchmark scripts.
- [ ] Further code refinement, algorithm stability improvements, and adaptation to state-of-the-art LLMs.

## Setup

Install Blender 5.1.1 and add `blender` to your PATH. IOHP uses Blender’s bundled Python and NumPy.

**Model API**

Set `IOHP_API_BASE` to the API base URL including the version prefix, `IOHP_MODEL` to the model ID, and `IOHP_API_KEY` if authentication is required. The endpoint must support Chat Completions with JSON object output.

**Asset retrieval**

Pass `--catalog <path>` for a JSON catalog mapping labels to lists of asset records. Each record requires a `file` path relative to the catalog. Optional fields are `scale` for conversion to meters and `rotation` for X rotation and clockwise yaw in degrees. Use `--front <path>` for a trusted 3D-FRONT pickle index containing `label_search_index` and `jid_to_mesh_path`.

**Asset generation**

Set up TRELLIS.2 in [trellis2/](trellis2/) and pass the worker base URL with `--trellis-url`. The worker accepts `input_text` at `POST /generate` and returns a GLB or a `job_id` with HTTP 202. For queued jobs, `GET /job/{id}` returns HTTP 202 while processing and a GLB when ready. When both sources are enabled, exact catalog matches take priority.

**Optional image generation**

Set `IOHP_IMAGE_MODEL` for image generation or editing. The image endpoint must return `b64_json`. Set `IOHP_IMAGE_BASE` and `IOHP_IMAGE_KEY` for a separate service.

## Usage

Run from the repository root. Choose one input and at least one asset source.

```text
blender -b --factory-startup --python-exit-code 1 -P main.py -- <input> <asset sources> [--out <directory>] [--no-render]
```

- `--prompt "<description>"` parses the scene and plans interactions using the model API.
- `--input <directory>` reuses saved `parser.json` and `planner.json` without calling the model.
- `--reference <image>` supplies a scene reference to both planning stages with `--prompt`. Use a vision-capable model.
- `--count N` or `--count MIN MAX` constrains the number of primary furniture instances with `--prompt`.
- `--asset-images` generates reference grids for missing assets. The TRELLIS.2 worker must accept a base64 PNG in `input_image` alongside `input_text`.
- `--textures tile` or `--textures full` generates wall and floor maps.
- `--out` sets the output directory. The default is `result/`.
- `--no-render` skips image rendering.

Open `scene.blend` and enable the IOHP collection to inspect the proxies. Object transforms and proxy poses are stored in `layout.json`.

We recommend adding requirements for the number of furniture items and room size to the input to obtain a better scenario.

## Citation

If you find our work useful for your research, please consider citing our paper.

```bibtex
@inproceedings{chen2026spatially,
  title     = {Spatially Feasible {3D} Indoor Scene Generation via {Interaction-Oriented Human Proxy}},
  author    = {Chen, Xinyuan and Shao, Mingwen and Zhang, Qiao and Zhan, Qinglin and Lv, Xiang and Yang, Boyuan and Shi, Jixuan and Meng, Lingzhuang and Liu, Chang and Song, Shanshan and Jian, Ling},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
}
```
