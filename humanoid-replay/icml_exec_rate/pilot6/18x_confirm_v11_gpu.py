#!/usr/bin/env python3
"""Base-only HY-Motion generation; runnable exclusively within a Slurm intern allocation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from borderline.confirm_v11 import legal_gpu_context,check_preregistration
O=ROOT/"data/runs/confirm/confirm_v11_20261029"


def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


def put(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+".tmp");temp.write_text(json.dumps(d,indent=1)+"\n");temp.replace(p)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--stage",choices=["smoke","full"],required=True);args=ap.parse_args()
    allocation=legal_gpu_context()
    manifest=json.loads((O/"manifest.json").read_text());c=json.loads((O/"preregistration.json").read_text())
    check_preregistration((ROOT/"configs/confirm_v11.toml").read_bytes(),manifest["preregistration_sha256"],c["seeds"])
    for p,h in manifest["frozen_code"].items():
        if sha(p)!=h:raise RuntimeError("frozen implementation changed: "+p)
    if args.stage=="full":
        smoke_gate=json.loads((O/"smoke/pass.json").read_text())
        if smoke_gate["status"]!="pass" or smoke_gate["preregistration_sha256"]!=manifest["preregistration_sha256"]:
            raise RuntimeError("CPU smoke acceptance required")
    smoke=set(c["smoke_prompt_ids"]);prompts=[p for p in c["prompts"] if (p["idx"] in smoke)==(args.stage=="smoke")]
    # No CUDA imports or probes precede the allocation guard.
    import torch
    import numpy as np
    sys.path.insert(0,str(ROOT/"scripts/align"))
    from hy_common import load_pipeline
    from borderline.paths import HYMOTION_ROOT
    if sha(HYMOTION_ROOT/"ckpts/tencent/HY-Motion-1.0/latest.ckpt")!=manifest["base_checkpoint_sha256"]:
        raise RuntimeError("base checkpoint changed")
    if sha(HYMOTION_ROOT/"ckpts/tencent/HY-Motion-1.0/config.yml")!=manifest["base_config_sha256"]:
        raise RuntimeError("base model configuration changed")
    pipe=load_pipeline(torch.device("cuda:0"),text_encoder=True)
    from hymotion.pipeline.body_model import construct_smpl_data_dict
    samples=O/"generation/samples";samples.mkdir(parents=True,exist_ok=True)
    receipts=O/"generation/receipts";receipts.mkdir(parents=True,exist_ok=True)
    ledger=O/"generation/attempts.jsonl"
    old=[json.loads(l) for l in ledger.read_text().splitlines()] if ledger.exists() else []
    attempted={r["motion_id"] for r in old}
    for p in prompts:
        for slot,seed in enumerate(c["seeds"]):
            mid=f"hy_{p['idx']}_s{slot:03d}"
            filename=f"{int(p['idx']):08d}_{slot:03d}.npz"
            out=samples/filename;receipt=receipts/(mid+".json")
            if receipt.exists():
                d=json.loads(receipt.read_text())
                if d["seed"]!=seed or d["sample_sha256"]!=sha(out):raise RuntimeError("sample provenance mismatch")
                continue
            if mid in attempted:raise RuntimeError("incomplete generation attempt retained; no automatic resampling: "+mid)
            if len(attempted)>=c["generation_ceiling"]:raise RuntimeError("generation ceiling reached")
            record=dict(motion_id=mid,prompt=p["idx"],seed=seed,slot=slot,stage=args.stage,allocation=allocation,time=time.time())
            with ledger.open("a") as f:f.write(json.dumps(record)+"\n");f.flush();os.fsync(f.fileno())
            attempted.add(mid)
            with torch.inference_mode():
                output=pipe.generate(p["text"],[seed],c["duration_seconds"],cfg_scale=c["cfg_scale"])
                smpl=construct_smpl_data_dict(output["rot6d"][0].clone(),output["transl"][0].clone())
            data={"gender":np.array([smpl.get("gender","neutral")],dtype=str)}
            for key in ("Rh","trans","poses","betas"):
                if key in smpl:
                    v=smpl[key];data[key]=v.detach().cpu().numpy() if isinstance(v,torch.Tensor) else np.asarray(v)
            if not all(np.isfinite(data[k]).all() for k in ("trans","poses")):raise RuntimeError("invalid generated sample")
            temp=out.with_suffix(".npz.tmp")
            with temp.open("wb") as f:np.savez_compressed(f,**data)
            temp.replace(out)
            put(receipt,dict(**record,sample=str(out),sample_sha256=sha(out),preregistration_sha256=manifest["preregistration_sha256"]))
            print(json.dumps(dict(stage=args.stage,motion_id=mid,generated_total=len(attempted))),flush=True)
    put(O/("generation/"+args.stage+"_complete.json"),dict(stage=args.stage,n_prompts=len(prompts),n_samples=len(prompts)*16,
        allocation=allocation,preregistration_sha256=manifest["preregistration_sha256"],finished_at=time.time()))


if __name__=="__main__":main()
