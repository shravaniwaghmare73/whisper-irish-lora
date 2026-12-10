"""wlora: fine-tune Whisper for Irish-accented English with LoRA and measure what changed.

wlora prepare                          leave-one-speaker-out folds, replay and check clips (results/manifest.json)
wlora eval --tag base                  base model on every Irish clip + 4 other accents
wlora train --recipe replay            one LoRA adapter per fold (runs/replay/fold0..2)
wlora eval --tag replay --runs runs/replay
wlora compare results/base.json results/naive.json results/replay.json
wlora report                           chart of the changes and per-speaker WER -> docs/results.png

Recipes: naive (lr 1e-3, r 32), gentle (lr 3e-4, r 16), replay (gentle + other-accent replay).
Training and evaluation skip work that is already on disk, so an interrupted run can be resumed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

DEFAULT_MODEL = "openai/whisper-small"

RECIPES = {
    "naive": {"lr": 1e-3, "lora_r": 32, "epochs": 6, "replay_ratio": 0.0},
    "gentle": {"lr": 3e-4, "lora_r": 16, "epochs": 6, "replay_ratio": 0.0},
    "replay": {"lr": 3e-4, "lora_r": 16, "epochs": 6, "replay_ratio": 1.0},
}


def fetch(name: str, idx: list[int]) -> dict[int, tuple]:
    """Row index -> (16 kHz audio, text, speaker)."""
    from .data import decode, load_subset

    ds = load_subset(name)
    out = {}
    for i in idx:
        r = ds[i]
        out[i] = (decode(r["audio"]), r["text"], int(r["speaker_id"]))
    return out


def manifest(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"{p} not found: run `wlora prepare` first")
    m = json.loads(p.read_text())
    if "folds" not in m:
        raise SystemExit(f"{p} is from an older version: run `wlora prepare` again")
    return m


def cmd_prepare(a):
    from .data import prepare

    m = prepare(Path(a.manifest), a.dev_share, a.others, a.replay, a.seed)
    print(f"Irish speakers (clips): {m['speakers']}")
    for k, f in enumerate(m["folds"]):
        print(
            f"fold {k}: test speaker {f['test_speaker']} ({len(f['test'])} clips) | train {len(f['train'])} | dev {len(f['dev'])}"
            f" | dropped {f['dropped_shared_text']} clips sharing a sentence with the test speaker | {m['train_hours_per_fold'][k]} h"
        )
        for n in f["notes"]:
            print("  note:", n)
    print(f"forgetting check: {sum(map(len, m['others'].values()))} clips; replay pool: {sum(map(len, m['replay'].values()))} clips")


def _model(model_id: str, adapter: str | None):
    from .model import device, load

    model, processor = load(model_id, adapter)
    dev = device()
    model.to(dev)
    if dev == "cuda":
        model.half()
    return model, processor, dev


def _fold_adapter(runs: Path, k: int) -> tuple[str | None, str]:
    summary = runs / f"fold{k}" / "train_summary.json"
    if not summary.exists():
        raise SystemExit(f"{summary} not found: run `wlora train` for this recipe first")
    s = json.loads(summary.read_text())
    if not s.get("beats_base_on_dev", True):
        return None, "base (adapter did not beat the untouched model on dev)"
    return str(runs / f"fold{k}" / "adapter"), "adapter"


def cmd_eval(a):
    import torch

    from .data import OTHER_ACCENTS, TARGET, irish_eval_order
    from .evaluate import average_over_folds, normaliser, save, score
    from .model import transcribe

    out = Path(f"results/{a.tag}.json")
    if out.exists() and not a.force and "fold_models" in json.loads(out.read_text()):
        print(f"{out} exists, skipping (use --force to redo)")
        return
    m = manifest(a.manifest)
    order = irish_eval_order(m)
    t0 = time.time()
    irish = fetch(TARGET, order)
    others = {} if a.irish_only else {n: fetch(n, m["others"][n]) for n in OTHER_ACCENTS}
    print(f"audio loaded ({time.time() - t0:.0f}s)")

    fold_models = [(None, "base")] * len(m["folds"]) if not a.runs else [_fold_adapter(Path(a.runs), k) for k in range(len(m["folds"]))]
    irish_hyps: dict[int, str] = {}
    other_hyps: dict[str, list[list[str]]] = {n: [] for n in others}
    used, cache = [], {}
    for k, fold in enumerate(m["folds"]):
        adapter, what = fold_models[k]
        used.append(what)
        if adapter not in cache:  # the base model is loaded once and shared by all base folds
            cache.clear()
            cache[adapter] = _model(a.model, adapter)
        model, processor, dev = cache[adapter]
        hyps = transcribe(model, processor, [irish[i][0] for i in fold["test"]], batch_size=a.batch_size)
        irish_hyps.update(zip(fold["test"], hyps))
        for n, rows in others.items():
            if a.runs or k == 0:
                other_hyps[n].append(transcribe(model, processor, [r[0] for r in rows.values()], batch_size=a.batch_size))
            else:
                other_hyps[n].append(other_hyps[n][0])
        print(f"  fold {k} ({what}): {time.time() - t0:.0f}s")

    norm = normaliser(processor)
    result = {"tag": a.tag, "model": a.model, "runs": a.runs, "fold_models": used, "subsets": {}}
    result["subsets"][TARGET] = score(
        TARGET, [irish[i][1] for i in order], [irish_hyps[i] for i in order], [irish[i][2] for i in order], norm
    )
    for n, rows in others.items():
        result["subsets"][n] = average_over_folds(n, [r[1] for r in rows.values()], other_hyps[n], norm)
    for n, r in result["subsets"].items():
        print(f"  {n:<16} WER {r['wer']:.2%}")
    result["seconds"] = round(time.time() - t0)
    result["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    save(result, out)
    print(f"wrote {out}")


def cmd_train(a):
    from .data import REPLAY_ACCENTS, TARGET
    from .model import load
    from .train import train

    m = manifest(a.manifest)
    recipe = {**RECIPES[a.recipe], **{k: v for k, v in [("lr", a.lr), ("epochs", a.epochs)] if v is not None}}
    runs = Path(a.out or f"runs/{a.recipe}")
    todo = [k for k in range(len(m["folds"])) if not (runs / f"fold{k}" / "train_summary.json").exists()]
    if not todo:
        print(f"all folds of {runs} are trained")
        return
    irish = fetch(TARGET, sorted({i for f in m["folds"] for i in f["train"] + f["dev"]}))
    replay_audio, replay_text = [], []
    if recipe["replay_ratio"] > 0:
        for n in REPLAY_ACCENTS:
            for audio, text, _ in fetch(n, m["replay"][n]).values():
                replay_audio.append(audio)
                replay_text.append(text)
    print(f"recipe {a.recipe}: {json.dumps(recipe)}  folds to train: {todo}")
    for k in todo:
        f = m["folds"][k]
        print(f"\nfold {k}: test speaker {f['test_speaker']}, train {len(f['train'])} clips, dev {len(f['dev'])} clips")
        model, processor = load(a.model)
        s = train(
            model, processor,
            [irish[i][0] for i in f["train"]], [irish[i][1] for i in f["train"]],
            [irish[i][0] for i in f["dev"]], [irish[i][1] for i in f["dev"]],
            runs / f"fold{k}", epochs=recipe["epochs"], lr=recipe["lr"], batch_size=a.batch_size, grad_accum=a.grad_accum,
            lora_r=recipe["lora_r"], patience=a.patience, seed=a.seed + k,
            replay_audio=replay_audio, replay_text=replay_text, replay_ratio=recipe["replay_ratio"],
        )  # fmt: skip
        s["recipe"] = a.recipe
        (runs / f"fold{k}" / "train_summary.json").write_text(json.dumps(s, indent=1))
        print(
            f"fold {k}: dev WER {s['dev_wer_before']:.2%} -> {s['best_dev_wer']:.2%} after {s['epochs_run']} epochs ({s['train_minutes']} min)"
        )
        del model


def cmd_compare(a):
    from .evaluate import compare

    runs = [json.loads(Path(p).read_text()) for p in a.results]
    ref, rest = runs[0], runs[1:]
    tags = [r["tag"] for r in runs]
    print("\nWER by subset (Irish: every clip scored by a model that never heard that speaker; others: mean over the fold models)\n")
    print("| Subset | " + " | ".join(tags) + " |")
    print("|---|" + "---|" * len(tags))
    for sub in ref["subsets"]:
        print(f"| {sub} | " + " | ".join(f"{r['subsets'][sub]['wer']:.2%}" if sub in r["subsets"] else "-" for r in runs) + " |")
    spk = ref["subsets"][next(iter(ref["subsets"]))].get("per_speaker_wer", {})
    if spk:
        print("\nIrish WER per held-out speaker\n")
        print("| Speaker | " + " | ".join(tags) + " |")
        print("|---|" + "---|" * len(tags))
        for s in spk:
            print(
                f"| {s} | "
                + " | ".join(f"{r['subsets'][next(iter(r['subsets']))]['per_speaker_wer'].get(s, float('nan')):.2%}" for r in runs)
                + " |"
            )
    out = {}
    for r in rest:
        c = compare(ref, r)
        out[r["tag"]] = c
        print(f"\n{r['tag']} vs {ref['tag']} (negative = fewer errors; 95% CI from 2,000 paired bootstrap resamples)\n")
        print("| Subset | Change | Relative | 95% CI | p(not better) |")
        print("|---|---|---|---|---|")
        for sub, x in c.items():
            print(
                f"| {sub} | {x['delta']:+.2%} | {x['relative']:+.0%} | [{x['ci95'][0]:+.2%}, {x['ci95'][1]:+.2%}] | {x['p_not_better']:.3f} |"
            )
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"\nwrote {a.out}")


def cmd_report(a):
    from .report import plot

    plot(Path("results"), Path(a.out))
    print(f"wrote {a.out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="wlora", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default="results/manifest.json")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare")
    s.add_argument("--dev-share", type=float, default=0.15)
    s.add_argument("--others", type=int, default=100, help="clips per forgetting-check accent")
    s.add_argument("--replay", type=int, default=150, help="clips per replay accent")
    s.add_argument("--seed", type=int, default=13)
    s.set_defaults(fn=cmd_prepare)
    e = sub.add_parser("eval")
    e.add_argument("--tag", required=True)
    e.add_argument("--runs", help="folder with fold0..N adapters; omit for the base model")
    e.add_argument("--model", default=DEFAULT_MODEL)
    e.add_argument("--batch-size", type=int, default=16)
    e.add_argument("--irish-only", action="store_true")
    e.add_argument("--force", action="store_true")
    e.set_defaults(fn=cmd_eval)
    t = sub.add_parser("train")
    t.add_argument("--recipe", choices=sorted(RECIPES), default="replay")
    t.add_argument("--out")
    t.add_argument("--model", default=DEFAULT_MODEL)
    t.add_argument("--lr", type=float)
    t.add_argument("--epochs", type=int)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--grad-accum", type=int, default=2)
    t.add_argument("--patience", type=int, default=2)
    t.add_argument("--seed", type=int, default=13)
    t.set_defaults(fn=cmd_train)
    c = sub.add_parser("compare")
    c.add_argument("results", nargs="+", help="result files; the first is the reference")
    c.add_argument("--out", default="results/comparison.json")
    c.set_defaults(fn=cmd_compare)
    r = sub.add_parser("report")
    r.add_argument("--out", default="docs/results.png")
    r.set_defaults(fn=cmd_report)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
