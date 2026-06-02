"""celllearn command-line interface.

    celllearn harvest      # Stage 1
    celllearn dataset      # Stage 2
    celllearn train        # Stage 4
    celllearn index        # Stage 7
    celllearn infer  ITEM  # Stage 6
    celllearn upload ITEM  # Stage 9
    celllearn review ITEM  # Stage 8
    celllearn similar ITEM # Stage 7 query
    celllearn run          # Stages 1->9 end-to-end
    celllearn retrain      # Stage 10 (re-harvest approved + train v+1)

Override any config key:  ``--set model.encoder=uni data.patch_size=256``
"""
from __future__ import annotations

import argparse
import json
import sys

from .config import load_config
from .pipeline import Pipeline


def _overrides(pairs: list[str] | None) -> dict:
    out = {}
    for item in pairs or []:
        for token in item.split() if " " in item else [item]:
            if "=" not in token:
                raise SystemExit(f"--set expects key=value, got '{token}'")
            key, val = token.split("=", 1)
            out[key.strip()] = val.strip()
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="celllearn", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-c", "--config", default="configs/default.yaml")
    p.add_argument("--set", action="append", default=[], dest="overrides",
                   metavar="KEY=VAL",
                   help="config override key=value (repeatable; place before the command)")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("harvest", "dataset", "train", "index", "run", "retrain"):
        sub.add_parser(name)
    for name in ("infer", "upload", "review", "similar", "predict"):
        sp = sub.add_parser(name)
        sp.add_argument("item_id", nargs="?", default=None,
                        help="slide item id (default: data.unknown_item_ids)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, _overrides(args.overrides))
    pipe = Pipeline(cfg)
    cmd = args.command

    if cmd == "harvest":
        df = pipe.harvest(); print(df.head().to_string()); return 0
    if cmd == "dataset":
        print(json.dumps(pipe.build_dataset(), indent=2)); return 0
    if cmd == "train":
        print(json.dumps(pipe.train(), indent=2, default=str)); return 0
    if cmd == "index":
        idx = pipe.build_index(); print(f"indexed {len(idx)} annotations"); return 0
    if cmd == "run":
        print(json.dumps(pipe.run_full(), indent=2, default=str)); return 0
    if cmd == "retrain":
        print(json.dumps(pipe.retrain(), indent=2, default=str)); return 0

    items = [args.item_id] if args.item_id else cfg.data.unknown_item_ids
    for item_id in items:
        if cmd == "infer":
            dets = pipe.infer(item_id)
            print(f"{item_id}: {len(dets)} detections")
        elif cmd == "upload":
            pipe.upload(item_id, pipe.infer(item_id))
        elif cmd == "review":
            pipe.review(item_id, pipe.infer(item_id))
        elif cmd == "similar":
            dets = pipe.find_similar(item_id)
            print(f"{item_id}: {len(dets)} detections matched against the index")
        elif cmd == "predict":
            # infer (reusing cached detections if present) -> upload -> review, one process
            dets = pipe.run_unknown(item_id, use_cache=True)
            print(f"{item_id}: {len(dets)} detections uploaded + reviewed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
