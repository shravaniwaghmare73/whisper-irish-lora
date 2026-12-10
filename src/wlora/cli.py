"""wlora: fine-tune Whisper for Irish-accented English with LoRA and measure what changed.

wlora prepare                         build speaker- and text-disjoint splits (results/manifest.json)
wlora eval --tag base                 score the base model: Irish test speakers + 4 other accents
wlora train                           LoRA fine-tuning on the Irish training speakers (runs/lora)
wlora eval --tag lora --adapter runs/lora/adapter
wlora compare results/base.json results/lora.json      paired bootstrap per subset
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

DEFAULT_MODEL = "openai/whisper-small"


def fetch(name: str, idx: list[int]) -> tuple[list, list[str], list[int]]:
    from .data import decode, load_subset

    ds = load_subset(name)
    rows = [ds[i] for i in idx]
    return [decode(r["audio"]) for r in rows], [r["text"] for r in rows], [int(r["speaker_id"]) for r in rows]


def manifest(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"{p} not found: run `wlora prepare` first")
    return json.loads(p.read_text())


def cmd_prepare(a):
    from .data import prepare

    m = prepare(Path(a.manifest), a.test_share, a.dev_share, a.others, a.seed)
    sp = m["split"]
    print(json.dumps(m["counts"], indent=1))
    print(f"test speakers {sp['test_speakers']}  dev speakers {sp['dev_speakers']}")
    print(
        f"dropped {sp['dropped_shared_text']} training clips whose sentence also occurs in dev/test; {m['train_hours']} h of training audio"
    )
    for n in sp["notes"]:
        print("note:", n)


def cmd_eval(a):
    import torch

    from .data import OTHER_ACCENTS, TARGET
    from .evaluate import normaliser, save, score
    from .model import device, load, transcribe

    m = manifest(a.manifest)
    model, processor = load(a.model, a.adapter)
    dev = device()
    model.to(dev)
    if dev == "cuda":
        model.half()
    norm = normaliser(processor)
    result = {"tag": a.tag, "model": a.model, "adapter": a.adapter, "subsets": {}}
    subsets = [(TARGET, m["split"]["test"])] + [(n, m["others"][n]) for n in OTHER_ACCENTS if not a.irish_only]
    t0 = time.time()
    for name, idx in subsets:
        audio, refs, spk = fetch(name, idx)
        hyps = transcribe(model, processor, audio, batch_size=a.batch_size)
        result["subsets"][name] = score(name, refs, hyps, spk if name == TARGET else None, norm)
        print(f"  {name:<16} WER {result['subsets'][name]['wer']:.2%}  ({len(idx)} clips, {time.time() - t0:.0f}s)")
    result["seconds"] = round(time.time() - t0)
    result["gpu"] = torch.cuda.get_device_name(0) if dev == "cuda" else dev
    save(result, Path(f"results/{a.tag}.json"))
    print(f"wrote results/{a.tag}.json")


def cmd_train(a):
    from .data import TARGET
    from .model import load
    from .train import train

    m = manifest(a.manifest)
    model, processor = load(a.model)
    tr_audio, tr_text, _ = fetch(TARGET, m["split"]["train"])
    dv_audio, dv_text, _ = fetch(TARGET, m["split"]["dev"])
    print(f"train {len(tr_audio)} clips, dev {len(dv_audio)} clips")
    s = train(model, processor, tr_audio, tr_text, dv_audio, dv_text, Path(a.out), a.epochs, a.lr, a.batch_size, a.grad_accum,
              lora_r=a.lora_r, patience=a.patience, seed=a.seed)  # fmt: skip
    print(json.dumps({k: v for k, v in s.items() if k != "history"}, indent=1))


def cmd_compare(a):
    from .evaluate import compare

    ra, rb = json.loads(Path(a.a).read_text()), json.loads(Path(a.b).read_text())
    c = compare(ra, rb)
    print(f"\n{rb['tag']} vs {ra['tag']} (negative delta = fewer errors; 95% CI from 2,000 paired bootstrap resamples)\n")
    print(f"| Subset | WER {ra['tag']} | WER {rb['tag']} | Change | Relative | 95% CI | p(not better) |")
    print("|---|---|---|---|---|---|---|")
    for sub, r in c.items():
        print(
            f"| {sub} | {r['wer_a']:.2%} | {r['wer_b']:.2%} | {r['delta']:+.2%} | {r['relative']:+.0%} | [{r['ci95'][0]:+.2%}, {r['ci95'][1]:+.2%}] | {r['p_not_better']:.3f} |"
        )
    Path(a.out).write_text(json.dumps(c, indent=1))
    print(f"\nwrote {a.out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="wlora", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default="results/manifest.json")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare")
    s.add_argument("--test-share", type=float, default=0.25)
    s.add_argument("--dev-share", type=float, default=0.1)
    s.add_argument("--others", type=int, default=100, help="clips per other accent")
    s.add_argument("--seed", type=int, default=13)
    s.set_defaults(fn=cmd_prepare)
    e = sub.add_parser("eval")
    e.add_argument("--tag", required=True)
    e.add_argument("--model", default=DEFAULT_MODEL)
    e.add_argument("--adapter")
    e.add_argument("--batch-size", type=int, default=16)
    e.add_argument("--irish-only", action="store_true")
    e.set_defaults(fn=cmd_eval)
    t = sub.add_parser("train")
    t.add_argument("--model", default=DEFAULT_MODEL)
    t.add_argument("--out", default="runs/lora")
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--grad-accum", type=int, default=2)
    t.add_argument("--lora-r", type=int, default=32)
    t.add_argument("--patience", type=int, default=2)
    t.add_argument("--seed", type=int, default=13)
    t.set_defaults(fn=cmd_train)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--out", default="results/comparison.json")
    c.set_defaults(fn=cmd_compare)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
