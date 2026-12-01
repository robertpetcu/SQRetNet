"""Post-hoc ablations of final EMA experimental residual heads on validation.

Standalone companion to ablate_residual.py. Does not train or modify checkpoints.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch

from .dataset import PairedTransform, RetinaDataset
from .model_experimental import ExperimentalHRNet, SplitScore, spec_for
from .model_hrnet import CHANNELS
from .objectives import predict
from .train import load_fold, ordinal_score, scores, seed_everything, loader


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--experiment", required=True)
    p.add_argument("--root", type=Path, default=Path("sl2026-retina-set-c"))
    p.add_argument("--splits", type=Path, default=Path("outputs/stage2/cv_splits.npz"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)

    c = json.loads((a.run / "config.json").read_text())
    metrics = json.loads((a.run / "metrics.json").read_text())
    if c["loss"] != "coral" or c["pilot"]:
        raise ValueError("Expected a complete non-pilot CORAL run")
    if c.get("experiment") != a.experiment:
        raise ValueError(f"Experiment mismatch: {c['experiment']} != {a.experiment}")
    if a.run.name.startswith("C_"):
        match = re.fullmatch(r"C_(.+?)(_ep40)?(?:_s(43|44))?", a.run.name)
        if match is None:
            raise ValueError("Invalid cluster run name")
        name, duration, seed = match.groups()
        expected_seed = int(seed) if seed else 42
        if name != a.experiment or c.get("seed") != expected_seed:
            raise ValueError("Cluster run name does not match --experiment/seed")
        if name.startswith("n30_") and c["epochs"] != 30:
            raise ValueError("Expected 30-epoch configuration")
        if duration and c["epochs"] != 40:
            raise ValueError("Expected 40-epoch configuration")
    if spec_for(a.experiment).topology not in ("residual", "boost"):
        raise ValueError("Expected residual or boost topology")
    if c["split_sha256"] != hashlib.sha256(a.splits.read_bytes()).hexdigest():
        raise ValueError("Split checksum mismatch")
    if not c.get("channels_last", False):
        raise ValueError("Expected modern channels_last checkpoint")
    if c.get("fold") != 0 or c.get("seed") not in (42, 43, 44) or c.get("amp") != "bf16":
        raise ValueError("Unexpected modern screening protocol")
    if c.get("workers") != a.workers or c.get("batch_size") != 32:
        raise ValueError("Use the original data loader settings")
    if metrics.get("checkpoint") != "final_ema":
        raise ValueError("Expected final EMA metrics")
    if str(torch.__version__) != c.get("torch_version"):
        raise ValueError(f"Torch version differs: {torch.__version__} vs {c.get('torch_version')}")
    seed_everything(c["seed"], c.get("deterministic", False))
    _, va, _ = load_fold(a.root, a.splits, c["fold"])
    ds = RetinaDataset(
        a.root, va, PairedTransform(c["size"], train=False, clahe=c["clahe"])
    )
    model = ExperimentalHRNet(a.experiment, pretrained=False, head_norm=c["head_norm"])
    ckpt = torch.load(a.run / "last.pt", map_location="cpu", weights_only=True)
    if ckpt["epoch"] != c["epochs"]:
        raise ValueError("Checkpoint is not from the final epoch")
    model.load_state_dict(ckpt["ema"], strict=True)
    del ckpt
    model = model.to(a.device).eval()
    model.backbone.to(memory_format=torch.channels_last)
    if not isinstance(model.classifier.score, SplitScore):
        raise TypeError("Expected SplitScore")

    captured, yy, ids, normal = [], [], [], []
    hook = model.classifier.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach().float().cpu())
    )
    amp = c["amp"] != "off" and a.device.startswith("cuda")
    dtype = torch.bfloat16 if c["amp"] == "bf16" else torch.float16
    device_type = torch.device(a.device).type
    batches = loader(ds, argparse.Namespace(batch_size=c["batch_size"], workers=a.workers, device=a.device), False, c["seed"])
    try:
        for i, (x, mask, y, idx) in enumerate(batches, 1):
            with torch.autocast(device_type=device_type, dtype=dtype, enabled=amp):
                o = model(x.to(a.device, non_blocking=True, memory_format=torch.channels_last), mask.to(a.device, non_blocking=True))
            normal.append(o.float().cpu())
            yy.append(y.numpy())
            ids.append(idx.numpy())
            if i % 10 == 0 or i == len(batches):
                print(f"{a.run.name}: validation {i}/{len(batches)}", flush=True)
    finally:
        hook.remove()

    features = torch.cat(captured).to(a.device)
    y, indices = np.concatenate(yy), np.concatenate(ids)
    if not np.array_equal(indices, va):
        raise ValueError("Validation indices mismatch")
    C = sum(CHANNELS)
    g, r = features[:, :C], features[:, C:]
    if r.shape[1] != model.classifier.score.regional_readout.in_features:
        raise ValueError("Captured features incompatible with regional readout")
    result = {}
    saved = {"indices": indices, "labels": y}

    def add(name: str, logits: torch.Tensor) -> None:
        hard = predict(logits, "coral").cpu().numpy()
        ordinal = ordinal_score(logits, "coral", model.classifier).cpu().numpy()
        result[name] = scores(y, hard, ordinal)
        saved[name + "_predictions"] = hard
        saved[name + "_scores"] = ordinal

    def head(gg: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
        # ExperimentalHRNet.forward disables autocast for the entire head.
        with torch.autocast(device_type=device_type, enabled=False):
            return torch.cat([
                model.classifier(torch.cat((gg[i:i+c["batch_size"]],
                                            rr[i:i+c["batch_size"]]), dim=-1))
                for i in range(0, len(gg), c["batch_size"])
            ])

    original = torch.cat(normal).to(a.device)
    add("normal", original)
    rebuilt = head(g, r)
    add("reconstructed", rebuilt)
    agreement = float(np.mean(saved["normal_predictions"] == saved["reconstructed_predictions"]))
    with np.load(a.run / "predictions.npz") as prev:
        if not (np.array_equal(prev["indices"], indices) and np.array_equal(prev["labels"], y)):
            raise ValueError("Saved prediction indices/labels mismatch")
        saved_agreement = float(np.mean(prev["predictions"] == saved["normal_predictions"]))
    if agreement != 1.0 or not torch.allclose(original, rebuilt, rtol=1e-5, atol=1e-5):
        raise RuntimeError(f"Head reconstruction failed: agreement={agreement}, "
                           f"max error={(original-rebuilt).abs().max().item()}")
    print(f"Normal vs saved agreement: {saved_agreement:.6f}", flush=True)
    if saved_agreement != 1.0:
        raise RuntimeError("Normal predictions differ from saved predictions; inspect before interpreting.")

    if not np.isclose(result["normal"]["qwk"], metrics["qwk"], atol=1e-10, rtol=0):
        raise ValueError("Original validation QWK differs")

    add("no_regional", head(g, torch.zeros_like(r)))
    add("no_global", head(torch.zeros_like(g), r))
    add("constant_regional", head(g, r.mean(0, keepdim=True).expand_as(r)))
    for seed in range(2026, 2031):
        perm = np.random.default_rng(seed).permutation(len(r))
        add(f"permuted_{seed}", head(g, r[torch.as_tensor(perm, device=r.device)]))

    with torch.autocast(device_type=device_type, enabled=False):
        sg = model.classifier.score.global_readout(g).flatten()
        sr = model.classifier.score.regional_readout(r).flatten()
    saved["global_score"] = sg.cpu().numpy()
    saved["regional_score"] = sr.cpu().numpy()
    result["diagnostics"] = {
        "global_mean": sg.mean().item(),
        "regional_mean": sr.mean().item(),
        "global_rms": sg.square().mean().sqrt().item(),
        "regional_rms": sr.square().mean().sqrt().item(),
        "global_std": sg.std(unbiased=False).item(),
        "regional_std": sr.std(unbiased=False).item(),
        "original_reported_qwk": metrics["qwk"],
        "prediction_agreement_normal_vs_saved": saved_agreement,
        "prediction_agreement_reconstructed_vs_normal": agreement,
        "reconstruction_max_abs_logit_error": (original - rebuilt).abs().max().item(),
        "experiment": a.experiment,
        "channels_last": True,
        "torch_version": str(torch.__version__),
        "fold": c["fold"],
        "training_seed": c["seed"],
        "training_epochs": c["epochs"],
        "split_sha256": c["split_sha256"],
        "constant_source": "unlabelled validation feature mean; diagnostic only",
    }
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "metrics.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(a.output / "predictions.npz", **saved)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
