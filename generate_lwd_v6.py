"""Quota-controlled sharp-interface v6. Run in VAE_LWD2p5Inversion with its .venv.
v5 stays immutable. See docs/lwd_v6.md for commands and replay.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy, copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from lwd_vae import generation as g
from lwd_vae.dataset import LWDVAEDataset

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "datasets/lwd_v5"
CONFIG = ROOT / "configs/lwd_v6.json"
VERSION = "2.2.0-v6"
EVENTS = ("fault", "pinchout", "erosion", "fluid_contact")
BANDS = ("slow", "medium", "fast")
SIZES = dict(zip(g.SPLITS, (40000, 2000, 2000, 1000, 1000)))
PILOT = dict(zip(g.SPLITS, (400, 200, 200, 100, 100)))
SEED = 20261219


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha_obj(a):
    return hashlib.sha256(json.dumps(a, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, obj):
    with Path(path).open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def build_config(parent, pilot=False):
    require(parent["generator_sha256"] == digest(g.__file__), "v5 generator differs from archive")
    c = g.validate_config(parent["config"])
    require(parent["config_sha256"] == sha_obj(c) and c["splits"] == SIZES, "v5 mismatch")
    c["seed"] = SEED + (1000000 if pilot else 0)
    c["splits"] = PILOT if pilot else SIZES
    c["properties"]["gradational_probability"] = 0.
    c["stratigraphy"]["thick_bed_probability"] = 0.05
    k = c["components"]
    k["undulation"].update(probability=1., count=[1, 1], amplitude_ft=[.1, .5])
    k["fault"]["second_fault_probability"] = 0.
    # The original interval validator forbids equal endpoints. Only the v6
    # sharp contact takes this fixed value. _Scene._ramp then uses z >= zc.
    c = g.validate_config(c)
    c["components"]["fluid_contact"]["transition_ft"] = [0., 0.]
    q = c["v6"] = {
        "base_config_sha256":parent["config_sha256"],
        "policy":"Final visible layers and separately verified events. Component probabilities are scheduled, not independent.",
        "layers_percent":[5,5,42.5,42.5,5], "ood_layers_percent":[0,5,45,45,5],
        "multi_extra_percent":[60,40], "pace_percent":[50,35,15],
        "scale_ft":{"slow":[18.,30.],"medium":[9.,18.],"fast":[4.,9.]},
        "max_amp_ft":{"slow":.5,"medium":.5,"fast":.30},
        "min_residual_in":.5, "max_slow_residual_in":2.,
        "single_event_pct":{"fault":45, "pinchout":37, "erosion":3, "fluid_contact":15},
        "pair_event_pct":{"fault+pinchout":60, "fault+fluid_contact":20, "pinchout+fluid_contact":15,
                          "fault+erosion":2, "pinchout+erosion":2, "erosion+fluid_contact":1},
        "thin_ft":.5, "min_layer_cells":128, "max_draws_per_target":10000,
        "single_layer":"One thick bed following folded bedding via its nonzero internal trend. No added events.",
        "wave_check":"Subtract least-squares line from material uplift along window centre. Compare actual units to the line-only scene.",
        "seed_rule":"[seed, split_id, bucket_batch, candidate_ordinal]; replay with this module and record.v6."
    }
    for key in EVENTS:
        p = q["single_event_pct"][key]*.60 + sum(w for e,w in q["pair_event_pct"].items() if key in e.split("+"))*.40
        c["components"][key]["probability"] = round(.95*p/100,6)
    return c


def largest_remainders(n, weights):
    vals = np.array(weights,dtype=float)*n/100.
    out = np.floor(vals).astype(int)
    out[np.argsort(-(vals-out),kind="stable")[:n-int(out.sum())]] += 1
    return out.tolist()


def split_counts(c, split):
    q = c["v6"]
    return largest_remainders(c["splits"][split], q["ood_layers_percent" if split.startswith("ood_") else "layers_percent"])


def schedule(c, split):
    # Shuffle the positions independently of the physical random stream.
    rng = np.random.default_rng([c["seed"],g.SPLITS.index(split),0xFFFF])
    counts = split_counts(c,split)
    groups = defaultdict(list)
    # A cycle of 20 has 10 slow, 7 medium, 3 fast. Carry remainder across groups.
    cycle = [0,1,0,2,0,1,0,1,0,1,0,2,0,1,0,1,0,2,0,1]
    offset = 0
    for n,total in enumerate(counts,1):
        sizes = [total] if n==1 else [0]+largest_remainders(total,c["v6"]["multi_extra_percent"])
        for ne,size in enumerate(sizes):
            groups[ne].extend((n,BANDS[cycle[(offset+i)%20]]) for i in range(size))
            offset += size
    result=[]
    for ne,rows in groups.items():
        if not ne:
            result.extend((n,pace,"") for n,pace in rows)
            continue
        weights = c["v6"]["single_event_pct" if ne==1 else "pair_event_pct"]
        types = [k for k,t in zip(weights,largest_remainders(len(rows),list(weights.values()))) for _ in range(t)]
        rng.shuffle(types)
        # A visible pinchout under erosional cover needs at least three distinct units.
        for j,event in enumerate(types):
            if event=="pinchout+erosion" and rows[j][0]==2:
                i=next(i for i in range(len(rows)-1,-1,-1) if rows[i][0]>2 and types[i]!=event)
                types[i],types[j]=types[j],types[i]
        result.extend((n,pace,events) for (n,pace),events in zip(rows,types))
    rng.shuffle(result)
    require(len(result)==c["splits"][split],"schedule count")
    return result


def requested(c, pace, events):
    local = deepcopy(c)
    k = local["components"]
    k["undulation"]["wavelength_ft"] = c["v6"]["scale_ft"][pace]
    k["undulation"]["amplitude_ft"][1] = c["v6"]["max_amp_ft"][pace]
    for key in EVENTS:
        k[key]["probability"] = float(key in events)
    local["stratigraphy"]["thick_bed_probability"] = float(not events)
    return local


def reject(reason):
    raise g.RejectedSample(reason)


def bend(p, frame, pace, q, y):
    # Fit the background without using dip, fault throw or erosion as evidence of a wave.
    u,_=frame.to_us(y[0],0.)
    v=g._uplift(p["undulation"],u)
    u0=u-u.mean()
    slope=float((v@u0)/(u0@u0))
    intercept=float(v.mean()-slope*u.mean())
    delta=float(12*np.ptp(v-slope*u))
    if delta < q["min_residual_in"] or (pace=="slow" and delta>q["max_slow_residual_in"]):
        reject("wave_residual")
    return slope,intercept,delta


def thick(cfg, rng, pace, rec, y,z):
    p=rec["parameters"]
    frame=g._Frame(p["dip_deg"],*p["dip_pivot_yz_ft"])
    u,s=frame.to_us(y,z)
    p["undulation"]=g._undulation(rng,cfg["components"]["undulation"],(float(u.min()),float(u.max())))
    slope,bias,delta=bend(p,frame,pace,cfg["v6"],y)
    folded=s+g._uplift(p["undulation"],u)
    v=p["thick_bed_log10rho"]+p["trend_log10"]*((folded-folded.min())/np.ptp(folded)-.5)
    diff=abs(p["trend_log10"]*(folded-(s+slope*u+bias))/np.ptp(folded))
    changed=int((diff>1.e-6).sum())
    if changed<cfg["quality"]["min_visible_cells"]: reject("thick_invisible")
    p.update(gradational_cells=0,fluid_contact=None,erosion=None,faults=None,pinchout=None)
    rec.update(tags=["undulation","thick_bed"],span_log10=float(np.ptp(v)))
    rec["v6"]=dict(layers=1,pace=pace,events=[],wave_residual_in=delta,wave_cells=changed,
                   layer_cells=[int(y.size)],event_cells={},column_runs=[1,1,1],thin=False,geological_column_hist=[int(y.shape[1])])
    return v.astype(np.float32),rec


def interpret(cfg, rng, split, pace, events, wanted):
    model, rec, scene, (y,z) = g._draw(cfg,rng,split)
    if scene is None:
        require(not events,"Unexpected one-layer draw")
        return thick(cfg,rng,pace,rec,y,z)
    p=rec["parameters"]
    n=len(p["visible_layers"])
    if n not in wanted: reject("layer_quota")
    if set(rec["tags"]).intersection(EVENTS)!=set(events): reject("missing_event")
    require(p["gradational_cells"]==0 and "gradational" not in rec["tags"],"gradational cells")
    thin=any(a["thickness_ft"]<cfg["v6"]["thin_ft"] for a in p["visible_layers"])
    if pace!="slow" and thin: reject("thin_needs_slow")
    slope,bias,delta=bend(p,scene.frame,pace,cfg["v6"],y)
    values,units,blended=scene.evaluate(y,z)
    require(not blended.any() and np.array_equal(values.astype(np.float32),model),"material mismatch")
    geo=units % g._WATER
    sizes=np.unique(geo,return_counts=True)[1]
    require(len(sizes)==n,"geological units")
    if int(sizes.min())<cfg["v6"]["min_layer_cells"]: reject("sliver")
    # Number of distinct geological units per column (fluid zones and repeats merged).
    unique_by_column=sum(np.any(geo==k,axis=0).astype(int) for k in np.unique(geo))
    minimum=cfg["quality"]["min_visible_cells"]
    if scene.fluid:
        f=scene.fluid
        require(f["transition_ft"]==0. and np.array_equal(scene._ramp(z),z>=f["contact_z_ft"]),"ramp")
        both=(units[1:]>=g._WATER)&(units[:-1]<g._WATER)&(geo[1:]==geo[:-1])
        if int(both.sum())<minimum: reject("no_crossing")
        if not np.all(np.abs(np.diff(values,axis=0)[both])>.20): reject("hidden_contact")
    # Compare to identical bedding with the wave replaced by its fitted straight line.
    linear=copy(scene)
    linear.undulation=[]
    mat=linear.material
    def straight(yy,zz,skip_fault=None):
        u,s=mat(yy,zz,skip_fault)
        return u,s+slope*u+bias
    linear.material=straight
    alt,other,_=linear.evaluate(y,z)
    changed=int(np.count_nonzero(((other%g._WATER)!=geo)&(np.abs(values-alt)>1.e-6)))
    if changed<minimum: reject("wave_invisible")
    visible={}
    for key in events:
        opts={"skip_fault":0} if key=="fault" else {"skip":(key,)}
        alt,other,_=scene.evaluate(y,z,**opts)
        cells=int(np.count_nonzero((units!=other)&(np.abs(values-alt)>1.e-6)))
        if cells<minimum*(3 if key=="pinchout" else 1): reject("masked_"+key)
        visible[key]=cells
    runs=1+np.count_nonzero(np.diff(units,axis=0),axis=0)
    rec["v6"]=dict(layers=n,pace=pace,events=list(events),wave_residual_in=delta,wave_cells=changed,
                   layer_cells=sizes.tolist(),event_cells=visible,column_runs=[int(runs.min()),float(np.median(runs)),int(runs.max())],
                   thin=thin,geological_column_hist=np.bincount(unique_by_column,minlength=n+1)[1:].tolist())
    return model,rec

def make_batches(plan):
    bins=defaultdict(list)
    for i,(n,pace,events) in enumerate(plan):
        bins[pace,events].append((n,i))
    batches=[]
    for (pace,events),rows in bins.items():
        # Share the candidate stream across layer targets for each event/pace stratum.
        for off in range(0,len(rows),48):
            batches.append((len(batches),pace,events,rows[off:off+48]))
    return sorted(batches,key=lambda b:("fluid_contact" not in b[2],b[1]!="slow",-len(b[-1])))


def generate_batch(c, split, item):
    batch,pace,mask,rows=item
    events=mask.split("+") if mask else []
    cfg=requested(c,pace,events)
    pending=defaultdict(list)
    for n,i in rows: pending[n].append(i)
    accepted=[]
    rejected=Counter()
    attempts=0
    while pending:
        seed=[c["seed"],g.SPLITS.index(split),batch,attempts]
        attempts+=1
        try:
            if attempts>len(rows)*c["v6"]["max_draws_per_target"]:
                raise RuntimeError((split,pace,events,pending,dict(rejected)))
            rng=np.random.default_rng(np.random.SeedSequence(seed))
            model,rec=interpret(cfg,rng,split,pace,events,pending)
        except g.RejectedSample as exc:
            rejected[str(exc)]+=1
            continue
        n=rec["v6"]["layers"]
        i=pending[n].pop()
        if not pending[n]: del pending[n]
        rec.update(index=i,sample_id=f"{split}:{i:08d}",seed_sequence=seed,accepted_attempt=0,
                   model_sha256=hashlib.sha256(model.astype("<f4",copy=False).tobytes()).hexdigest())
        accepted.append((i,model,rec))
    return accepted,rejected


def replay_sample(config, record, split):
    info=record["v6"]
    cfg=requested(config, info["pace"],info["events"])
    rng=np.random.default_rng(np.random.SeedSequence(record["seed_sequence"]))
    return interpret(cfg,rng,split,info["pace"],info["events"],[info["layers"]])


def generation_split(c, pool, split, stage):
    plan=schedule(c,split)
    rows=[None]*len(plan)
    folder=stage/split
    folder.mkdir()
    data=np.lib.format.open_memmap(folder/"log10rho.npy",mode="w+",shape=(len(plan),1,96,128),dtype="<f4")
    pending={pool.submit(generate_batch,c,split,b):b for b in make_batches(plan)}
    start=time.monotonic()
    done=0
    rejects=Counter()
    last=0
    for task in as_completed(list(pending)):
        b=pending.pop(task)
        try:
            accepted,rejected=task.result()
        except Exception:
            print("FAIL",split,b,flush=True)
            for t in pending:t.cancel()
            raise
        rejects.update(rejected)
        for i,model,rec in accepted:
            v=rec["v6"]
            require(rows[i] is None and (v["layers"],v["pace"],"+".join(v["events"]))==plan[i],"wrong bucket")
            rows[i]=rec
            data[i,0]=model
            done+=1
        if done-last>=1000 or not pending:
            elapsed=time.monotonic()-start
            print(f"{split} {done}/{len(rows)} | {sum(rejects.values())} rejected | {elapsed:.1f}s | {done/elapsed:.1f} accepted/s")
            last=done
    require(done==len(rows),"missing samples")
    data.flush()
    counts=Counter()
    tags=Counter()
    with (folder/"metadata.jsonl").open("x",encoding="utf8") as f:
        for rec in rows:
            v=rec["v6"]
            counts[v["layers"]]+=1
            tags.update(rec["tags"])
            f.write(json.dumps(rec,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
    require([counts[k] for k in range(1,6)]==split_counts(c,split),"wrong layer counts")
    mean=float(data.mean(dtype=np.float64))
    std=math.sqrt(sum(float(np.square(x.astype(np.float64)-mean).sum()) for x in np.array_split(data,max(1,len(rows)//256)))/data.size)
    spec={"count":done,"path":f"{split}/log10rho.npy","metadata":f"{split}/metadata.jsonl",
          "tag_counts":dict(tags),"contrast_counts":dict(Counter(r["contrast_class"] for r in rows)),
          "dip_counts":dict(Counter(r["dip_class"] for r in rows)),"rejected_draws":sum(rejects.values()),
          "min_log10rho":float(data.min()),"max_log10rho":float(data.max()),"mean_log10rho":mean,"std_log10rho":std,
          "v6":{"rejections":dict(rejects),"layer_counts":dict(counts),
                "pace_counts":dict(Counter(r["v6"]["pace"] for r in rows)),
                "event_counts":dict(Counter("+".join(r["v6"]["events"]) or "thick_bed" for r in rows))}}
    print(split,"layers",dict(counts),"events",spec["v6"]["event_counts"],"pace",spec["v6"]["pace_counts"])
    del data
    return spec


def verify(folder, replay=12):
    m=read(folder/"manifest.json")
    c=m["config"]
    require(m["config_sha256"]==sha_obj(c) and m["generator_sha256"]==digest(__file__),"version mismatch")
    require(m["v5_generator_sha256"]==digest(g.__file__),"generator drift")
    with np.load(folder/"grid.npz") as grid:
        for k,e in zip(("y","z"),g.grid_coordinates(c)[:2]):
            require(np.array_equal(grid[k+"_edges_ft"],e),"grid mismatch")
    seen=set()
    result={"splits":{},"sha256":{},"overlap":{}}
    for split in g.SPLITS:
        spec=m["splits"][split]
        ds=LWDVAEDataset(folder,split)
        ds.validate_all()
        arr=np.load(folder/spec["path"],mmap_mode="r",allow_pickle=False)
        lo,hi=c["resistivity"]["sampling_log10_bounds"]
        require(np.isfinite(arr).all() and arr.min()>=lo-1.e-6 and arr.max()<=hi+1.e-6,"range")
        plan=schedule(c,split)
        indices=set(np.linspace(0,len(plan)-1,num=min(replay,len(plan)),dtype=int))
        stats=Counter()
        with (folder/spec["metadata"]).open() as stream:
            for i,line in enumerate(stream):
                r=json.loads(line);p=r["parameters"];v=r["v6"];n,pace,mask=plan[i]
                actual=hashlib.sha256(arr[i,0].tobytes()).hexdigest()
                require(r["index"]==i and actual==r["model_sha256"] and actual not in seen,"duplicate/hash")
                seen.add(actual)
                layers=1 if "thick_bed" in r["tags"] else len(p["visible_layers"])
                require(layers==v["layers"]==n and len(v["layer_cells"])==n and sum(v["layer_cells"])==12288 and min(v["layer_cells"])>=c["v6"]["min_layer_cells"],"layers")
                require(sum(v["geological_column_hist"])==128 and len(v["geological_column_hist"])==n,"column counts")
                require(0==p["gradational_cells"] and not {"gradational","planar"}.intersection(r["tags"]),"blur/planar")
                require("undulation" in r["tags"] and len(p["undulation"])==1 and v["wave_cells"]>=12,"wave")
                term=p["undulation"][0]
                scale=term["wavelength_ft"] if term["kind"]=="sine" else 4*term["width_ft"]
                band="fast" if scale<9 else "medium" if scale<18 else "slow"
                require(band==v["pace"]==pace and .5<=v["wave_residual_in"] and
                        (pace!="slow" or v["wave_residual_in"]<=2.) and
                        (not v["thin"] or pace=="slow"),"pace/contrast")
                require(len(p["faults"] or [])<=1 and set(v["events"])==set(r["tags"]).intersection(EVENTS)
                        and set(v["events"])==set(v["event_cells"]) and "+".join(v["events"])==mask,"events")
                require(all(cnt>=(36 if k=="pinchout" else 12) for k,cnt in v["event_cells"].items()),"invisible")
                require(not p["fluid_contact"] or p["fluid_contact"]["transition_ft"]==0.,"ramp")
                if split=="ood_dip":require(15.<=abs(p["dip_deg"])<=25.,"OOD dip")
                else:require(abs(p["dip_deg"])<=15.,"dip")
                if split=="ood_contrast":require(2.5-1.e-8<=r["span_log10"]<=3.+1.e-8,"OOD span")
                else:require(r["span_log10"]<=2.5+1.e-8,"span")
                if i in indices:
                    val,metadata=replay_sample(c,r,split)
                    require(np.array_equal(val,arr[i,0]) and metadata["v6"]==v,"replay")
                stats["count"]+=1;stats["layer_"+str(n)]+=1;stats[pace]+=1;stats["extra_"+str(len(v["events"]))]+=1
                stats["thin"]+=int(v["thin"])
        require(stats["count"]==len(ds)==len(plan),"count")
        require([stats[t] for t in BANDS]==largest_remainders(len(plan),[50,35,15]),"wave quotas")
        require([stats["extra_1"],stats["extra_2"]]==largest_remainders(len(plan)-stats["layer_1"],[60,40]),"event quotas")
        result["splits"][split]=dict(stats,replayed=len(indices))
        for key in ("path","metadata"):
            result["sha256"][spec[key]]=digest(folder/spec[key])
        print("verified",split,len(ds),"replayed",len(indices))
    for name in ("manifest.json","grid.npz"):
        result["sha256"][name]=digest(folder/name)
    for old in (BASE,ROOT/"datasets/lwd_v4",*(ROOT.parent/"lwd2p5-DPnP/inputs/prior").glob("lwd_window_v*")):
        if not (old/"manifest.json").is_file(): continue
        matches=0
        for spec in read(old/"manifest.json")["splits"].values():
            with (old/spec["metadata"]).open() as f:
                matches+=sum(json.loads(line)["model_sha256"] in seen for line in f)
        result["overlap"][old.name]=matches
        require(matches==0,"overlap: "+old.name)
    result["unique"]=len(seen)
    print("distinct",len(seen),"overlap",result["overlap"])
    return result


def generate(c,parent,output,workers):
    require(not output.exists(),f"Destination exists: {output}")
    require(shutil.disk_usage(output.parent).free>3_000_000_000,"disk space")
    stage=Path(tempfile.mkdtemp(prefix="."+output.name+".building-",dir=output.parent))
    print("staging",stage,"workers",workers)
    start=time.monotonic()
    manifest=deepcopy(parent)
    manifest.update(generator_version=VERSION,generator_sha256=digest(__file__),config=c,config_sha256=sha_obj(c),
                    v5_generator_sha256=digest(g.__file__),splits={},numpy_version=np.__version__,
                    replay="generate_lwd_v6.replay_sample(config, record, split)")
    ye,ze,*_=g.grid_coordinates(c)
    np.savez(stage/"grid.npz",y_edges_ft=ye,z_edges_ft=ze)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split in g.SPLITS:
            manifest["splits"][split]=generation_split(c,pool,split,stage)
    write(stage/"manifest.json",manifest)
    result=verify(stage)
    write(stage/"audit_v6.json",result)
    require(not output.exists(),"destination appeared")
    stage.rename(output)
    print(f"Published {result['unique']} models at {output} | {time.monotonic()-start:.1f} seconds")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["config","pilot","full","verify"])
    ap.add_argument("--workers",type=int,default=12)
    ap.add_argument("--output",type=Path)
    opts=ap.parse_args()
    parent=read(BASE/"manifest.json")
    if opts.mode=="config":
        write(CONFIG,build_config(parent))
        print(CONFIG)
    else:
        pilot=opts.mode=="pilot"
        output=opts.output or (ROOT/("reports/lwd_v6_pilot" if pilot else "datasets/lwd_v6"))
        if opts.mode=="verify":
            audit=verify(output,replay=12)
            require(read(output/"audit_v6.json")==audit,"audit differs")
        else:
            require(1<=opts.workers<=32,"worker count")
            require(read(CONFIG)==build_config(parent),"v6 config drift")
            generate(build_config(parent,pilot),parent,output,opts.workers)
