"""第1问深度模型：早期融合 U-Net，跨区域验证（训练一个湖区，测试另一个湖区）。

输入 7 通道：B,G,R,NIR（/255）、SAR 归一化（默认按景 p75）、NDWI、NDVI
损失：BCE + Dice（可选 + 面积一致性项 --area-w）
运行：uv run python -m flood.train_unet --train 0 --epochs 40
      --train 0 表示用鄱阳湖区训练、洞庭湖区测试；--train 1 反之；--train cv 表示两区混合的空间 5 折
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp

from . import data, metrics
from .data import ROOT

OUT = ROOT / "outputs" / "p1_unet"


def make_inputs(d: data.Att1, sar_norm: str = "scene") -> np.ndarray:
    opt = d.opt.astype(np.float32) / 255.0
    sar_rel = data.sar_normalized(d, sar_norm).astype(np.float32)
    idx = data.indices(d.opt)
    x = np.concatenate([opt, sar_rel[:, None], idx["ndwi"][:, None], idx["ndvi"][:, None]], 1)
    x[~np.broadcast_to(d.valid[:, None], x.shape)] = 0
    return x.astype(np.float32)


def augment(x: torch.Tensor, y: torch.Tensor):
    if torch.rand(1) < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    if torch.rand(1) < 0.5:
        x, y = x.flip(-2), y.flip(-2)
    k = int(torch.randint(0, 4, (1,)))
    x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
    # SAR 辐射扰动：模拟不同传感器/拉伸（增益与 gamma）
    g = torch.empty(x.shape[0], 1, 1, device=x.device).uniform_(0.8, 1.25)
    gam = torch.empty(x.shape[0], 1, 1, device=x.device).uniform_(0.8, 1.25)
    x[:, 4] = (x[:, 4].clamp(min=0) * g) ** gam
    return x, y


def loss_fn(logit, y, valid, area_w=0.0):
    v = valid.float()
    bce = (F.binary_cross_entropy_with_logits(logit, y, reduction="none") * v).sum() / v.sum().clamp(min=1)
    p = torch.sigmoid(logit) * v
    inter = (p * y).sum((1, 2))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2)) + (y * v).sum((1, 2)) + 1)
    loss = bce + dice.mean()
    if area_w:
        # 面积一致性：预测软面积与真值面积的相对偏差（batch 聚合，避免小目标爆炸）
        loss = loss + area_w * (p.sum() - (y * v).sum()).abs() / ((y * v).sum() + 100.0)
    return loss


def predict(model, x: np.ndarray, dev, bs=16, tta=True) -> np.ndarray:
    model.eval()
    out = np.zeros((len(x), x.shape[2], x.shape[3]), np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(x), bs):
            xb = torch.from_numpy(x[i:i + bs]).to(dev)
            if tta:
                ps = []
                for fl in [None, -1, -2]:
                    xi = xb if fl is None else xb.flip(fl)
                    pi = torch.sigmoid(model(xi).float())[:, 0]
                    ps.append(pi if fl is None else pi.flip(fl))
                p = torch.stack(ps).mean(0)
            else:
                p = torch.sigmoid(model(xb).float())[:, 0]
            out[i:i + bs] = p.cpu().numpy()
    return out


def train_one(x, d, tr_idx, va_idx, args, dev, tag):
    torch.manual_seed(args.seed)
    model = smp.Unet(args.encoder, encoder_weights=args.weights, in_channels=x.shape[1], classes=1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(tr_idx) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    X = torch.from_numpy(x)
    Y = torch.from_numpy(d.label.astype(np.float32))
    V = torch.from_numpy(d.valid)
    best, best_state = -1, None
    for ep in range(args.epochs):
        model.train()
        perm = np.random.default_rng(args.seed + ep).permutation(tr_idx)
        tl = 0.0
        for i in range(0, len(perm), args.bs):
            b = perm[i:i + args.bs]
            xb, yb, vb = X[b].to(dev), Y[b].to(dev), V[b].to(dev)
            xyv = torch.cat([xb, yb[:, None], vb[:, None].float()], 1)
            xyv, _ = augment(xyv, xyv[:, :1])
            xb, yb, vb = xyv[:, :-2], xyv[:, -2], xyv[:, -1] > 0.5
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(xb)[:, 0].float()
            loss = loss_fn(logit, yb, vb, args.area_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(b)
        if (ep + 1) % 5 == 0 or ep == args.epochs - 1:
            pv = predict(model, x[va_idx], dev, tta=False)
            s, _ = metrics.evaluate(pv > 0.5, d.label[va_idx], d.valid[va_idx], d.pix_area[va_idx])
            score = s["F1"] - 0.5 * abs(s["RelAreaErr_agg"])
            if score > best:
                best, best_state = score, {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"[{tag}] ep {ep + 1:3d} loss {tl / len(tr_idx):.4f} val F1 {s['F1']:.3f} IoU {s['IoU']:.3f} "
                  f"RelAreaErr {s['RelAreaErr_agg']:+.3f}", flush=True)
    model.load_state_dict(best_state)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="0", help="0/1 = 用该区域训练、另一区域测试；cv = 空间5折")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--weights", default="imagenet")
    ap.add_argument("--area-w", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sar-norm", default="scene", choices=["scene", "tile", "raw"])
    ap.add_argument("--name", default="")
    args = ap.parse_args()
    if args.weights.lower() == "none":
        args.weights = None
    dev = torch.device("cuda")
    d = data.load()
    x = make_inputs(d, args.sar_norm)
    name = args.name or f"unet_{args.encoder}_train{args.train}_{args.sar_norm}_aw{args.area_w}"
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.train in ("0", "1"):
        tr_r = int(args.train)
        folds = data.kfold_blocks(d, k=5, seed=args.seed)
        in_tr = np.where(d.region == tr_r)[0]
        va_idx = in_tr[folds[in_tr] == 0]          # 训练区内留一折做验证/早停
        tr_idx = in_tr[folds[in_tr] != 0]
        te_idx = np.where(d.region != tr_r)[0]
        model = train_one(x, d, tr_idx, va_idx, args, dev, name)
        splits = [("test", te_idx)]
    else:
        folds = data.kfold_blocks(d, k=5, seed=args.seed)
        prob_all = np.zeros(d.label.shape, np.float32)
        for f in range(5):
            te = np.where(folds == f)[0]
            rest = np.where(folds != f)[0]
            va = rest[folds[rest] == (f + 1) % 5]
            tr = rest[folds[rest] != (f + 1) % 5]
            m = train_one(x, d, tr, va, args, dev, f"{name}-f{f}")
            prob_all[te] = predict(m, x[te], dev)
        te_idx = np.arange(len(d))
        model = None
        splits = [("cv", te_idx)]

    rows = []
    for split, idx in splits:
        prob = predict(model, x[idx], dev) if model is not None else prob_all[idx]
        pred = prob > 0.5
        s, tile = metrics.evaluate(pred, d.label[idx], d.valid[idx], d.pix_area[idx], prob=prob)
        s["BoundaryF1"] = metrics.boundary_f1(pred[::3], d.label[idx][::3])
        rows.append(dict(name=name, split=split, **s))
        tile.insert(0, "id", d.ids[idx])
        tile.to_csv(out / f"tiles_{split}.csv", index=False)
        np.savez_compressed(out / f"prob_{split}.npz", ids=d.ids[idx], prob=(prob * 255).astype(np.uint8))
        for r in (0, 1):
            m = d.region[idx] == r
            if m.any() and split == "cv":
                sr, _ = metrics.evaluate(pred[m], d.label[idx][m], d.valid[idx][m], d.pix_area[idx][m], prob=prob[m])
                rows.append(dict(name=name, split=f"cv-{data.REGION_NAMES[r]}", **sr))
    if model is not None:
        torch.save(model.state_dict(), out / "model.pt")
    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    cols = ["name", "split", "F1", "IoU", "Precision", "Recall", "Kappa", "A_true_km2", "A_pred_km2", "A_soft_km2",
            "RelAreaErr_agg", "RelAreaErr_soft", "MAE_tile_km2", "MedRAE_tile", "mIoU_tile", "BoundaryF1"]
    print(df.reindex(columns=cols).round(3).to_string(index=False))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
