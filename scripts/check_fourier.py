"""Independent endpoint K95 sensitivity analysis for addition.

Summing logits over a+b=s gives a one-dimensional sequence whose DFT at k
is precisely the raw two-dimensional coefficient at (k,k). Reconstruct every
prefix by irfft, avoiding assumptions about monotonicity of accuracy.
https://numpy.org/doc/stable/reference/routines.fft.html
"""
from datetime import datetime, timezone
import argparse
import json
import numpy as np
from check_endpoints import ROOT, OUT, ExperimentConfig, build_model, reference, torch, sha256, public_path


def prefixes(z, p, test):
    """Match the historical uncentered ranking, retaining the zero frequency."""
    s = np.add.outer(np.arange(p),np.arange(p)).ravel()%p
    sums = np.zeros((p,z.shape[1]),dtype=np.float64)
    np.add.at(sums,s,z)
    fft = np.fft.rfft(sums,axis=0)
    order = 1+np.argsort(-np.sum(abs(fft[1:])**2,axis=1),kind="stable")
    keep = np.zeros_like(fft)
    keep[0] = fft[0]
    hits = []
    for k in order:
        keep[k] = fft[k]
        classes = np.fft.irfft(keep,n=p,axis=0).argmax(1)
        hits.append(int(np.count_nonzero(classes[s[test]] == s[test])))
    passes = [100*c >= 95*len(test) for c in hits]
    first = next((i+1 for i,v in enumerate(passes) if v),None)
    return dict(first=first,correct=hits,falls_after_pass=any(a and not b for a,b in zip(passes,passes[1:])))


@torch.inference_mode()
def main():
    if torch.version.cuda is not None or torch.version.hip is not None:
        raise RuntimeError("CPU wheel required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", action="store_true", help="Only use published models")
    args = parser.parse_args()
    hub = {m["id"]:m for m in json.loads((ROOT/"reports/generated/hub.json").read_text("utf8"))}
    lookup = {r["id"]:r for r in json.loads(OUT.read_text("utf8"))["runs"]}
    data = ROOT/"results/audit"
    output = []
    log = ROOT/"logs"/datetime.now(timezone.utc).strftime("cpu-fourier-%Y%m%dT%H%M%SZ.log")
    for result in json.loads((data/"endpoints.json").read_text("utf8"))["checkpoints"]:
        row = lookup[result["id"]]
        if not row["task"].startswith("mod_add"):
            continue
        if args.public and result["id"] not in hub:
            continue
        r = json.loads((ROOT/row["source"]).read_text("utf8"))
        cfg = ExperimentConfig.from_dict(r["config"])
        t,p = cfg.task,cfg.task.modulus
        x,_,_,test,_ = reference(t.name,p,t.train_fraction,t.split_seed)
        width = x.size(1)
        path = ROOT/"checkpoints"/cfg.stage/(cfg.run_id+".pt")
        if args.public:
            path = public_path(hub[cfg.run_id])
        if sha256(path.read_bytes()).hexdigest()!=result["sha256"]:
            raise ValueError(f"Checkpoint changed for {cfg.run_id}")
        model = build_model(cfg.model,p+width-2,p+2 if width==4 else p,width,torch.device("cpu"))
        model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
        model.eval()
        def scores(batch):
            if cfg.loss.name!="harmonic":
                return model(batch)
            _,aux = model(batch,return_aux=True)
            # Avoid cancellation in the expanded squared norm for nearby prototypes.
            distances = (aux.final_hidden.double()[:, None] - model.unembed.weight.double()).norm(dim=-1)
            return -cfg.loss.harmonic_exponent*distances.clamp_min(1e-8).log()
        z = torch.cat([scores(b) for b in x.split(512)]).numpy()
        historical = prefixes(z[:,:p],p,test.numpy())
        full = historical if z.shape[1]==p else prefixes(z,p,test.numpy())
        record = dict(id=cfg.run_id,n=len(test),archived=r["final_fourier"]["k_95"],
                      numeric_classes=historical,all_classes=full)
        output.append(record)
        line = f"{datetime.now(timezone.utc).isoformat()} {cfg.run_id} archived={record['archived']} numeric={historical['first']} all={full['first']}"
        print(line,flush=True)
        with log.open("a",encoding="utf8") as file:
            print(line,file=file)
    target = ROOT/"build"/("public-fourier.json" if args.public else "local-fourier.json")
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
