import argparse, json, sys
from pathlib import Path
import bpy, numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
sys.dont_write_bytecode = True
from iohp.assets import instantiate, catalog_index
from iohp.model import run_stage
from iohp.schema import normalize_plan
from iohp.images import prepare
from iohp.contact import initialize
from iohp.solver import Solver, walkers, front_corners
from iohp.render import draw
from iohp.body import eye, limits


def snapshot(items, proxies):
    return dict(
        walkers=[
            dict(pair=pair, capsules=c.tolist())
            for pair, c in walkers([o for o in items.values() if o.primary], True)
        ],
        objects={
            key: dict(
                asset=o.mesh.path,
                position=o.pos.tolist(),
                yaw=o.yaw,
                size=o.size.tolist(),
                group=o.group,
                support=getattr(o, "support", None),
                boxes=o.world().tolist(),
            )
            for key, o in items.items()
        },
        proxies=[
            dict(
                host=q.host.id,
                type=q.kind,
                target=q.target.id if q.target else q.host.id,
                yaw=q.yaw,
                pose=q.pose,
                contact=dict(
                    object=q.goal.id,
                    hand="left" if q.hand == 4 else "right",
                    point=(q.target.pos + q.point).tolist(),
                    hand_center=q.world()[q.hand, 3:6].tolist(),
                )
                if q.goal
                else None,
                corners=front_corners(q.host).tolist() if q.kind == "V" else None,
                eye=eye(q.world()).tolist(),
                capsules=q.world().tolist(),
            )
            for q in proxies
        ],
    )


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--prompt")
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--trellis-url")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--count", type=int, nargs="+")
    parser.add_argument("--asset-images", action="store_true")
    parser.add_argument("--textures", choices=["tile", "full"])

    parser.add_argument("--out", type=Path, default=root / "result")
    parser.add_argument("--front", type=Path)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args(
        sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    )
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    index = catalog_index(args.catalog, args.front)
    if not index and not args.trellis_url:
        parser.error("Specify --catalog, --front or --trellis-url")
    refs = [args.reference] if args.reference else []
    eta = args.count
    if eta:
        if args.input or len(eta) > 2 or min(eta) < 1 or eta[0] > eta[-1]:
            parser.error("--count requires --prompt and a positive count or min max")
        eta = [eta[0], eta[-1]]
    mode = "generate" if args.trellis_url else "retrieve"
    if args.input:
        meta = json.loads((args.input / "parser.json").read_text(encoding="utf-8-sig"))
    else:
        meta = run_stage(
            root,
            out,
            "scene_parser",
            dict(
                request=args.prompt,
                catalog=sorted(index),
                mode=mode,
                eta=eta,
                reference_image=bool(refs),
            ),
            images=refs,
        )
    tiles, grids, textures = prepare(root, out, args, meta, index)
    assets = instantiate(meta, index, args.trellis_url, out / "generated", tiles)
    if args.input:
        plan = json.loads((args.input / "planner.json").read_text(encoding="utf-8-sig"))
    else:
        plan = run_stage(
            root,
            out,
            "interaction_planner",
            dict(
                scene=meta,
                mode=mode,
                reference_image=bool(refs),
                grid_order=list(tiles),
                objects={
                    kind: [
                        [
                            k,
                            meta.get("categories", {}).get(k, v),
                            meta.get("captions", {}).get(k, v),
                            *assets[k].size.tolist(),
                        ]
                        for k, v in meta[kind].items()
                    ]
                    for kind in ("large", "small")
                },
                generated_keys=[k for k, m in assets.items() if m.generated],
                sizes={k: m.size.tolist() for k, m in assets.items()},
                limits=limits.tolist(),
                templates=json.loads((root / "templates/poses.json").read_text()),
            ),
            images=refs + grids,
        )
    plan = normalize_plan(plan, meta, assets)
    results = []
    for i in range(len(plan["layouts"])):
        try:
            items, proxies, room = initialize(meta, plan, assets, i)
            solver = Solver(items, proxies, room)
            initial = snapshot(items, proxies)
            start = solver.step(True)[0].tolist()
            history, final = solver.run()
            if final[2] > 1e-6:
                raise ValueError("Unresolved visibility constraint")
        except ValueError as error:
            print("Skipping candidate", i, error, flush=True)
            continue
        if not np.isfinite(final).all():
            raise ArithmeticError(final)
        print("Candidate", i, start, final, flush=True)
        results.append((sum(final), i, items, proxies, initial, final))
    if not results:
        raise ValueError(
            "No feasible layout. Review the saved plans and measured asset sizes."
        )
    score, index, items, proxies, initial, final = min(results, key=lambda x: x[0])
    control, control_proxies, _ = initialize(meta, plan, assets, index)
    if initial != snapshot(control, control_proxies):
        raise RuntimeError("Non-deterministic initialization")
    Solver(control, control_proxies, room).run(False)
    data = dict(
        physical=snapshot(control, control_proxies),
        request=meta["request"],
        room=meta["room"],
        selected=index,
        initial=initial,
        refined=snapshot(items, proxies),
    )
    (out / "layout.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8"
    )
    draw(
        items,
        proxies,
        room,
        out,
        not args.no_render,
        control,
        control_proxies,
        textures,
    )


if __name__ == "__main__":
    main()
