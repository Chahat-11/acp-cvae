"""Web UI for the acp-cvae project.

A thin Flask layer over the code in src/. It does not reimplement any of the
science -- generation, the property calculations, the novelty check and the
AntiCP 2.0 call are all imported from or mirror src/, so the numbers the page
shows are the same numbers the CLI scripts produce.

Run:
    bash app/run.sh
    # or
    PYTHONPATH=src .venv/bin/python app/server.py

Then open http://127.0.0.1:5055

Endpoints
    GET  /                 the page
    GET  /api/meta         model config, parameter count, dataset + training stats
    GET  /api/history      training curves (from outputs/training_history.json)
    GET  /api/results      saved evaluation verdict and latent metrics
    GET  /api/latent.png   the saved PCA figure
    POST /api/generate     sample new peptides from the trained model
    POST /api/score        score sequences with both AntiCP 2.0 models
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import torch
from flask import Flask, jsonify, request, send_file, send_from_directory

from generate import (
    MIN_SCORABLE,
    composition_baseline,
    hydrophobicity,
    max_similarity_to_training,
    net_charge,
)
from model import ConditionalVAE
from peptides import MAX_LEN, decode, encode, load_split, pick_device
from score_with_anticp import DEFAULT_ANTICP_DIR, DEFAULT_ANTICP_PYTHON

OUTPUTS = REPO / "outputs"
STATIC = Path(__file__).resolve().parent / "static"

app = Flask(__name__, static_folder=None)

# Torch modules are not thread-safe for concurrent forward passes, and the dev
# server is threaded. One lock around every model call is plenty at this scale.
MODEL_LOCK = threading.Lock()

STATE: dict = {}


def startup(checkpoint: str = "cvae_ar.pt") -> None:
    """Load the checkpoint and the training actives once, at boot."""
    device = pick_device()
    path = OUTPUTS / checkpoint
    if not path.exists():
        sys.exit(f"No checkpoint at {path}. Train one first (see README).")

    blob = torch.load(path, map_location=device)
    config = blob["config"]
    net = ConditionalVAE(
        max_len=config["max_len"],
        latent_dim=config["latent_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config.get("dropout", 0.1),
    ).to(device)
    net.load_state_dict(blob["state_dict"])
    net.eval()

    print("Loading training peptides (for the novelty check)")
    x_train, y_train, train_df = load_split("train", MAX_LEN)
    actives = train_df[train_df["label"] == 1]["sequence"].tolist()

    STATE.update(
        device=device,
        checkpoint=checkpoint,
        config=config,
        model=net,
        n_params=sum(p.numel() for p in net.parameters()),
        actives=actives,
        n_train=len(train_df),
        n_active=int((train_df["label"] == 1).sum()),
        n_inactive=int((train_df["label"] == 0).sum()),
        # templates for analogue mode, as a padded tensor
        active_x=torch.tensor(
            [encode(s, config["max_len"]) for s in actives], dtype=torch.long
        ),
    )
    print(
        f"Loaded {checkpoint}: latent {config['latent_dim']}, "
        f"hidden {config['hidden_dim']}, {STATE['n_params']:,} parameters on {device}"
    )


# ----------------------------------------------------------------------------
# helpers


@torch.no_grad()
def activity_probabilities(sequences: list[str]) -> list[float]:
    """The model's OWN opinion of each sequence, via the internal activity head.

    This is NOT an independent judge -- it is the same head that shaped the
    latent space during training, and the page labels it as such. It is shown
    because it is what latent screening filters on, so it explains why screened
    sampling behaves differently.
    """
    net, device = STATE["model"], STATE["device"]
    max_len = STATE["config"]["max_len"]
    if not sequences:
        return []
    x = torch.tensor([encode(s, max_len) for s in sequences], dtype=torch.long)
    mu, _ = net.encode(x.to(device))
    return torch.sigmoid(net.activity_head(mu)).squeeze(-1).cpu().tolist()


def describe_sequences(sequences: list[str]) -> list[dict]:
    """Attach properties, novelty and the activity-head readout to each peptide."""
    actives = STATE["actives"]
    known = set(actives)
    probabilities = activity_probabilities(sequences)

    rows = []
    for sequence, probability in zip(sequences, probabilities):
        similarity = max_similarity_to_training(sequence, actives)
        rows.append(
            {
                "sequence": sequence,
                "length": len(sequence),
                "net_charge": round(net_charge(sequence), 2),
                "hydrophobicity": round(hydrophobicity(sequence), 3),
                "max_similarity_to_train": round(similarity, 3),
                "exact_copy": sequence in known,
                # same definition as src/generate.py: novel means not a copy and
                # under 90% 3-mer similarity to any training active
                "novel": bool(sequence not in known and similarity < 0.9),
                "activity_head": round(probability, 3),
            }
        )
    return rows


def summarise(rows: list[dict]) -> dict:
    """The same five checks src/generate.py prints, over one batch."""
    total = len(rows)
    valid = [r for r in rows if r["length"] >= MIN_SCORABLE]
    unique = {r["sequence"] for r in valid}
    novel = [r for r in valid if r["novel"]]
    copies = sum(1 for r in valid if r["exact_copy"])

    def mean(values):
        return round(sum(values) / len(values), 3) if values else 0.0

    return {
        "generated": total,
        "valid": len(valid),
        "valid_pct": round(100 * len(valid) / max(1, total), 1),
        "unique": len(unique),
        "unique_pct": round(100 * len(unique) / max(1, len(valid)), 1),
        "novel": len(novel),
        "novel_pct": round(100 * len(novel) / max(1, len(unique)), 1),
        "exact_copies": copies,
        "mean_length": round(mean([r["length"] for r in valid]), 1),
        "mean_charge": round(mean([r["net_charge"] for r in valid]), 2),
        "mean_hydrophobicity": mean([r["hydrophobicity"] for r in valid]),
        "mean_similarity": mean([r["max_similarity_to_train"] for r in valid]),
        "mean_activity_head": mean([r["activity_head"] for r in valid]),
    }


def esm_available() -> bool:
    try:
        from esm_classifier import MODEL_PATH

        import esm  # noqa: F401
    except Exception:
        return False
    return MODEL_PATH.exists()


def esm_bundle() -> dict:
    """Load the trained head and the frozen ESM-2 once, then keep them in memory.

    esm_classifier.score() reloads ESM-2 on every call, which is right for a CLI
    run and wrong for a server -- it would re-read the checkpoint on every click.
    """
    if "esm" not in STATE:
        import pickle

        from esm_classifier import MODEL_PATH, load_esm

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No trained ESM-2 head at {MODEL_PATH}. "
                "Train it with: python src/esm_classifier.py"
            )
        with open(MODEL_PATH, "rb") as fh:
            bundle = pickle.load(fh)

        print(f"Loading frozen {bundle['esm_model']} (first call only)…")
        model, batch_converter, layer = load_esm(bundle["esm_model"], STATE["device"])
        STATE["esm"] = {
            "pipeline": bundle["pipeline"],
            "name": bundle["esm_model"],
            "model": model,
            "batch_converter": batch_converter,
            "layer": layer,
        }
    return STATE["esm"]


def run_esm(sequences: list[str]) -> dict:
    """The third opinion: mean-pooled ESM-2 embeddings into the trained head.

    Unlike AntiCP's model 2, this one is order-aware -- the embedding of a
    residue depends on what surrounds it -- so shuffling a peptide changes its
    score. That is the whole reason it is worth having as a separate vote.
    """
    from esm_classifier import embed

    b = esm_bundle()
    matrix = embed(
        sequences, b["model"], b["batch_converter"], b["layer"],
        STATE["device"], quiet=True,
    )
    probabilities = b["pipeline"].predict_proba(matrix)[:, 1]
    return dict(zip(sequences, probabilities.tolist()))


def run_anticp_safely(sequences: list[str], model: int) -> dict:
    """Call the AntiCP 2.0 standalone and return {sequence: score}.

    src/score_with_anticp.py calls sys.exit on failure, which would kill the
    server, so the subprocess call is repeated here with errors raised instead.
    """
    anticp_dir = DEFAULT_ANTICP_DIR
    python = DEFAULT_ANTICP_PYTHON
    if not anticp_dir.is_dir():
        raise FileNotFoundError(f"AntiCP 2.0 folder not found: {anticp_dir}")
    if not python.exists():
        raise FileNotFoundError(f"AntiCP 2.0 Python not found: {python}")

    with tempfile.TemporaryDirectory() as tmp:
        fasta = Path(tmp) / "in.fasta"
        out = Path(tmp) / "out.csv"
        # Always FASTA: the plain-text reader counts the newline in the length
        # and silently drops 50-residue peptides.
        fasta.write_text(
            "".join(f">s{i}\n{s}\n" for i, s in enumerate(sequences))
        )
        result = subprocess.run(
            [
                str(python), "anticp2.py",
                "-i", str(fasta), "-o", str(out),
                "-m", str(model), "-d", "2",
            ],
            cwd=anticp_dir,  # it loads its model files by relative path
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"AntiCP 2.0 model {model} failed: "
                f"{(result.stderr or result.stdout).strip()[:400]}"
            )

        import pandas as pd

        scores = pd.read_csv(out)
        scores.columns = [c.strip().lstrip("# ") for c in scores.columns]
        scores["Sequence"] = scores["Sequence"].str.strip()
        return dict(zip(scores["Sequence"], scores["Score"].astype(float)))


# ----------------------------------------------------------------------------
# routes


@app.get("/")
def index():
    return send_file(STATIC / "index.html")


@app.get("/api/meta")
def meta():
    config = STATE["config"]
    history = []
    path = OUTPUTS / "training_history.json"
    if path.exists():
        history = json.loads(path.read_text())
    final = history[-1] if history else {}

    return jsonify(
        checkpoint=STATE["checkpoint"],
        device=str(STATE["device"]),
        latent_dim=config["latent_dim"],
        hidden_dim=config["hidden_dim"],
        max_len=config["max_len"],
        dropout=config.get("dropout", 0.1),
        n_params=STATE["n_params"],
        n_train=STATE["n_train"],
        n_active=STATE["n_active"],
        n_inactive=STATE["n_inactive"],
        epochs=len(history),
        final=final,
        anticp_available=bool(
            DEFAULT_ANTICP_DIR.is_dir() and DEFAULT_ANTICP_PYTHON.exists()
        ),
        esm_available=esm_available(),
        esm_metrics=(
            json.loads((OUTPUTS / "esm_classifier_metrics.json").read_text())
            if (OUTPUTS / "esm_classifier_metrics.json").exists()
            else None
        ),
    )


@app.get("/api/history")
def history():
    path = OUTPUTS / "training_history.json"
    if not path.exists():
        return jsonify(epochs=[])
    return jsonify(epochs=json.loads(path.read_text()))


@app.get("/api/results")
def results():
    def read(name):
        path = OUTPUTS / name
        return json.loads(path.read_text()) if path.exists() else None

    return jsonify(verdict=read("evaluation_verdict.json"),
                   latent=read("latent_metrics.json"))


@app.get("/api/latent.png")
def latent_png():
    path = OUTPUTS / "latent_space.png"
    if not path.exists():
        return jsonify(error="latent_space.png not found"), 404
    return send_file(path, mimetype="image/png")


@app.post("/api/generate")
def generate():
    body = request.get_json(force=True, silent=True) or {}

    n = max(1, min(int(body.get("n", 100)), 1000))
    label = 1.0 if int(body.get("label", 1)) == 1 else 0.0
    temperature = float(body.get("temperature", 1.0))
    temperature = min(max(temperature, 0.1), 3.0)
    threshold = min(max(float(body.get("threshold", 0.0)), 0.0), 0.999)
    mode = body.get("mode", "prior")
    noise = min(max(float(body.get("noise", 1.6)), 0.0), 4.0)
    seed = body.get("seed")

    net, device = STATE["model"], STATE["device"]

    with MODEL_LOCK:
        if seed is not None:
            torch.manual_seed(int(seed))

        if mode == "analogue":
            # Encode real actives, drift their latent vectors, decode. Needs a
            # template, unlike prior sampling.
            pool = STATE["active_x"]
            picks = torch.randint(0, len(pool), (n,))
            x = pool[picks]
            y = torch.full((n, 1), label)
            tokens = net.generate_analogue(
                x, y, device, noise=noise, temperature=temperature
            )
        else:
            tokens = net.generate(
                n, label=label, device=device,
                temperature=temperature, threshold=threshold,
            )

    sequences = [decode(row) for row in tokens]
    rows = describe_sequences(sequences)

    return jsonify(
        rows=rows,
        summary=summarise(rows),
        settings={
            "n": n, "label": int(label), "temperature": temperature,
            "threshold": threshold, "mode": mode, "noise": noise,
        },
    )


@app.post("/api/baseline")
def baseline():
    """The composition-matched control: same letters and lengths, random order."""
    import numpy as np

    body = request.get_json(force=True, silent=True) or {}
    n = max(1, min(int(body.get("n", 100)), 1000))
    rng = np.random.default_rng(int(body.get("seed", 0)))

    sequences = composition_baseline(STATE["actives"], n, rng)
    rows = describe_sequences(sequences)
    return jsonify(rows=rows, summary=summarise(rows))


@app.post("/api/score")
def score():
    """Consensus scoring: both AntiCP 2.0 models, ranked by the weaker one."""
    body = request.get_json(force=True, silent=True) or {}
    sequences = [s for s in body.get("sequences", []) if len(s) >= MIN_SCORABLE]
    if not sequences:
        return jsonify(error="No sequences of at least 5 residues to score."), 400

    sequences = sorted(set(sequences))[:600]
    with_esm = bool(body.get("with_esm", False)) and esm_available()

    try:
        m1 = run_anticp_safely(sequences, model=1)
        m2 = run_anticp_safely(sequences, model=2)
        esm = run_esm(sequences) if with_esm else {}
    except Exception as exc:  # surfaced in the page rather than killing the server
        return jsonify(error=str(exc)), 500

    scored = []
    for sequence in sequences:
        a, b = m1.get(sequence), m2.get(sequence)
        if a is None or b is None:
            continue
        votes = [a, b]
        row = {
            "sequence": sequence,
            "score_m1": round(a, 3),
            "score_m2": round(b, 3),
        }
        if with_esm:
            e = esm.get(sequence)
            if e is None:
                continue
            votes.append(e)
            row["score_esm"] = round(e, 3)
        # A candidate is only as good as its WEAKEST vote, so ranking by the
        # minimum means one enthusiastic model cannot carry it.
        row["consensus"] = round(min(votes), 3)
        row["agree"] = bool(all(v >= 0.8 for v in votes))
        scored.append(row)
    scored.sort(key=lambda r: r["consensus"], reverse=True)

    n = len(scored)
    both_strong = sum(1 for r in scored if r["agree"])

    def mean_of(key):
        values = [r[key] for r in scored if key in r]
        return round(sum(values) / len(values), 3) if values else None

    summary = {
        "scored": n,
        "with_esm": with_esm,
        "n_models": 3 if with_esm else 2,
        "mean_m1": mean_of("score_m1"),
        "mean_m2": mean_of("score_m2"),
        "both_strong": both_strong,
        "both_strong_pct": round(100 * both_strong / max(1, n), 1),
        "m1_strong": sum(1 for r in scored if r["score_m1"] >= 0.8),
        "m2_strong": sum(1 for r in scored if r["score_m2"] >= 0.8),
    }
    if with_esm:
        summary["mean_esm"] = mean_of("score_esm")
        summary["esm_strong"] = sum(1 for r in scored if r.get("score_esm", 0) >= 0.8)
        summary["esm_name"] = STATE["esm"]["name"]

    return jsonify(rows=scored, summary=summary)


@app.get("/<path:filename>")
def static_files(filename):
    return send_from_directory(STATIC, filename)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="cvae_ar.pt")
    # Not 5000: on macOS the AirPlay Receiver listens there on ::1, so
    # "localhost:5000" in a browser reaches AirTunes and returns 403.
    parser.add_argument("--port", type=int, default=5055)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    startup(args.checkpoint)
    print(f"\n  →  http://{args.host}:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
