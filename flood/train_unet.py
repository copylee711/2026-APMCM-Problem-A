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


def make_inputs(d: data.Att1, sar_norm: str = "scene", feats=()) -> np.ndarray:
    """基础 7 通道；feats 含 "dem" 时追加地形先验 3 通道（相对高程 1 km/3 km、坡度）。
    SAR 纹理（"tex"）在 GPU 上增强之后再算，见 add_tex。"""
    opt = d.opt.astype(np.float32) / 255.0
    sar_rel = data.sar_normalized(d, sar_norm).astype(np.float32)
    idx = data.indices(d.opt)
    chans = [opt, sar_rel[:, None], idx["ndwi"][:, None], idx["ndvi"][:, None]]
    if "dem" in feats:
        from . import dem
        f = dem.load()
        chans += [np.clip(f["rel1k"] / 10, -1, 3)[:, None], np.clip(f["rel3k"] / 20, -1, 3)[:, None],
                  np.clip(f["slope"] / 10, 0, 3)[:, None]]
    x = np.concatenate(chans, 1)
    x[~np.broadcast_to(d.valid[:, None], x.shape)] = 0
    return x.astype(np.float32)


def make_inputs_lowmem(d: data.Att1, chunk: int = 256) -> np.ndarray:
    """与 make_inputs 相同的 7 通道（SAR 按景归一化），分块计算、float16 存储，用于合并外部数据后的大样本。"""
    ref = data.sar_scene_ref(d)
    x = np.empty((len(d), 7) + d.sar.shape[1:], np.float16)
    for s in range(0, len(d), chunk):
        sl = slice(s, s + chunk)
        o = np.asarray(d.opt[sl])
        idx = data.indices(o)
        sar = np.clip(np.asarray(d.sar[sl], np.float32) / np.maximum(ref[sl], 1)[:, None, None], 0, 3)
        c = np.concatenate([o.astype(np.float32) / 255, sar[:, None], idx["ndwi"][:, None], idx["ndvi"][:, None]], 1)
        c[~np.broadcast_to(d.valid[sl][:, None], c.shape)] = 0
        x[sl] = c
    return x


def add_tex(x: torch.Tensor, on: bool) -> torch.Tensor:
    """SAR 局部纹理：5×5 局部均值、局部标准差、9×9 局部最小值（对斑点噪声和湿地边缘更稳健）。"""
    if not on:
        return x
    s = x[:, 4:5]
    if not TEX_MASK:      # 旧实现（第2问 B/C 系列）：无效像元按 0 参与池化，黑边附近最小值被拉成 0
        m = F.avg_pool2d(s, 5, 1, 2, count_include_pad=False)
        sd = (F.avg_pool2d(s * s, 5, 1, 2, count_include_pad=False) - m * m).clamp(min=0).sqrt()
        mn = -F.max_pool2d(-s, 9, 1, 4)
        return torch.cat([x, m, sd, mn], 1)
    # 掩膜池化：只用有效像元（SAR>0）计算邻域统计，无效像元输出置 0
    v = (s > 0).float()
    n = F.avg_pool2d(v, 5, 1, 2, count_include_pad=False).clamp(min=1e-6)
    m = F.avg_pool2d(s * v, 5, 1, 2, count_include_pad=False) / n
    sd = (F.avg_pool2d(s * s * v, 5, 1, 2, count_include_pad=False) / n - m * m).clamp(min=0).sqrt()
    mn = -F.max_pool2d(-(s + (1 - v) * 3.0), 9, 1, 4)      # 无效像元填上限 3，不参与取最小
    return torch.cat([x, m * v, sd * v, mn * v], 1)


TEX_MASK = False   # 默认旧实现：多种子对照中掩膜版未更优（见 docs/第2问结果.md §5.1）


AUG_GAIN = 1.25


def augment(x: torch.Tensor, y: torch.Tensor):
    if torch.rand(1) < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    if torch.rand(1) < 0.5:
        x, y = x.flip(-2), y.flip(-2)
    k = int(torch.randint(0, 4, (1,)))
    x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
    # SAR 辐射扰动：模拟不同传感器/拉伸（增益与 gamma）
    a = AUG_GAIN
    g = torch.exp(torch.empty(x.shape[0], 1, 1, device=x.device).uniform_(-np.log(a), np.log(a)))
    gam = torch.exp(torch.empty(x.shape[0], 1, 1, device=x.device).uniform_(-np.log(a), np.log(a)))
    s = (x[:, 4].clamp(min=0) * g) ** gam
    x[:, 4] = s.clamp(max=3.0) if TEX_MASK else s     # 截断到输入尺度 [0,3]（旧实现未截断）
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


TEX = False
BOUND_W = 0.0     # 边界辅助头权重（0 = 不用）；边界标签 = 真值掩膜的形态学梯度（宽约 2×BOUND_R+1 像元）
BOUND_R = 1


def boundary_target(y):
    """y: (B,H,W) 0/1 → 形态学梯度（膨胀减腐蚀）。"""
    k = 2 * BOUND_R + 1
    y4 = y[:, None]
    dil = F.max_pool2d(y4, k, 1, BOUND_R)
    ero = -F.max_pool2d(-y4, k, 1, BOUND_R)
    return (dil - ero)[:, 0]


def predict(model, x: np.ndarray, dev, bs=16, tta=True) -> np.ndarray:
    model.eval()
    out = np.zeros((len(x), x.shape[2], x.shape[3]), np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(x), bs):
            xb = add_tex(torch.from_numpy(x[i:i + bs]).to(dev).float(), TEX)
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
    model = smp.Unet(args.encoder, encoder_weights=args.weights, in_channels=x.shape[1] + (3 if TEX else 0),
                     classes=2 if BOUND_W > 0 else 1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(tr_idx) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    X = torch.from_numpy(x)
    Y = torch.from_numpy(d.label)
    V = torch.from_numpy(d.valid)
    best, best_state = -1, None
    for ep in range(args.epochs):
        model.train()
        perm = np.random.default_rng(args.seed + ep).permutation(tr_idx)
        tl = 0.0
        for i in range(0, len(perm), args.bs):
            b = perm[i:i + args.bs]
            xb, yb, vb = X[b].to(dev).float(), Y[b].to(dev).float(), V[b].to(dev)
            xyv = torch.cat([xb, yb[:, None], vb[:, None].float()], 1)
            xyv, _ = augment(xyv, xyv[:, :1])
            xb, yb, vb = xyv[:, :-2], xyv[:, -2], xyv[:, -1] > 0.5
            xb = add_tex(xb, TEX)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb).float()
            logit = out[:, 0]
            loss = loss_fn(logit, yb, vb, args.area_w)
            if BOUND_W > 0:                # 边界辅助头：BCE + Dice，只在有效像元上
                bt = boundary_target(yb) * vb.float()
                loss = loss + BOUND_W * loss_fn(out[:, 1], bt, vb)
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
    ap.add_argument("--train", default="0", help="0/1 = 用该区域训练、另一区域测试；cv = 空间5折；ext/ext0/ext1/extall 见下")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--weights", default="imagenet")
    ap.add_argument("--area-w", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sar-norm", default="scene", choices=["scene", "tile", "raw"])
    ap.add_argument("--name", default="")
    ap.add_argument("--feats", default="", help="逗号分隔：dem（地形先验）、tex（SAR 纹理）、lee（Lee 斑点滤波）")
    ap.add_argument("--aug-gain", type=float, default=1.25, help="SAR 增益/gamma 扰动范围 [1/a, a]")
    ap.add_argument("--out", default="p1_unet")
    ap.add_argument("--drop", default="", choices=["", "opt", "sar"], help="模态消融：置零光学或 SAR 通道")
    ap.add_argument("--tex-mask", action="store_true", help="纹理池化掩膜无效像元、增强后截断到 [0,3]（对照用，未更优）")
    ap.add_argument("--legacy", action="store_true", help="兼容旧参数：等同默认")
    ap.add_argument("--boundary", type=float, default=0.0, help="边界辅助头损失权重（0 = 关闭）")
    ap.add_argument("--boundary-r", type=int, default=1, help="边界标签半宽（像元）")
    ap.add_argument("--val", default="att", choices=["att", "ext"], help="ext0/ext1 模式的验证集：湖区留出折 / 合肥事件")
    args = ap.parse_args()
    global TEX, AUG_GAIN, OUT, TEX_MASK, BOUND_W, BOUND_R
    TEX_MASK = args.tex_mask and not args.legacy
    BOUND_W, BOUND_R = args.boundary, args.boundary_r
    feats = [f for f in args.feats.split(",") if f]
    TEX, AUG_GAIN, OUT = "tex" in feats, args.aug_gain, ROOT / "outputs" / args.out
    if args.weights.lower() == "none":
        args.weights = None
    dev = torch.device("cuda")
    d = data.load()
    if "lee" in feats:     # SAR 斑点滤波（Lee 5×5），在归一化之前做
        d.sar = data.lee_filter(d.sar, d.valid)
    ext = args.train.startswith("ext")
    if ext:
        # 外部数据 Sen2GF3Floods（已剔除与附件1重叠的整个事件）；region ≥100 为外部事件
        assert "dem" not in feats and args.sar_norm == "scene"
        from . import s2gf3
        d = data.concat(d, s2gf3.load())
        x = make_inputs_lowmem(d)
    else:
        x = make_inputs(d, args.sar_norm, feats)
    if args.drop == "opt":    # 模态消融：只用 SAR（光学 4 波段与 NDWI/NDVI 置零）
        x[:, [0, 1, 2, 3, 5, 6]] = 0
    elif args.drop == "sar":  # 只用灾前光学
        x[:, 4] = 0
    name = args.name or f"unet_{args.encoder}_train{args.train}_{args.sar_norm}_aw{args.area_w}"
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if ext:
        # ext：只用外部事件训练，两个湖区都作测试；ext0/ext1：外部事件 + 该湖区训练，另一湖区测试
        rng = np.random.default_rng(args.seed)
        e_idx = np.where(d.region >= 100)[0]
        ev = np.unique(d.region[e_idx])
        meta = pd.read_csv(s2gf3.MM / "meta.csv")
        va_ev = np.unique(100 + meta.event[meta.event_name == s2gf3.VAL_EVENT].values)   # 合肥事件做验证/早停
        tr_idx = e_idx[~np.isin(d.region[e_idx], va_ev)]
        va_idx = e_idx[np.isin(d.region[e_idx], va_ev)]
        test_r = [0, 1]
        if args.train in ("ext0", "ext1"):
            tr_r = int(args.train[-1])
            att = np.where(d.region < 100)[0]
            folds = data.kfold_blocks(data.Att1(**{k: getattr(d, k)[att] for k in data.Att1.__dataclass_fields__}),
                                      k=5, seed=args.seed)
            in_tr = att[(d.region[att] == tr_r)]
            f_tr = folds[d.region[att] == tr_r]
            if args.val == "att":     # 用该湖区留出的一折做验证（与 B 系列一致）
                tr_idx = np.concatenate([tr_idx, va_idx, in_tr[f_tr != 0]])
                va_idx = in_tr[f_tr == 0]
            else:                     # 仍用合肥事件验证，湖区全部进训练
                tr_idx = np.concatenate([tr_idx, in_tr])
            test_r = [1 - tr_r]
        elif args.train == "extall":     # 第3问部署：外部事件 + 两个湖区全部训练，合肥事件验证，不留测试集
            tr_idx = np.concatenate([tr_idx, np.where(d.region < 100)[0]])
            test_r = []
        print(f"train {len(tr_idx)}  val {len(va_idx)}  外部事件 {len(ev)}（验证事件 {va_ev}）", flush=True)
        model = train_one(x, d, tr_idx, va_idx, args, dev, name)
        splits = [("test", np.where(np.isin(d.region, test_r))[0])] if test_r else []
    elif args.train in ("0", "1"):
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
            if m.any() and (split == "cv" or ext):
                sr, _ = metrics.evaluate(pred[m], d.label[idx][m], d.valid[idx][m], d.pix_area[idx][m], prob=prob[m])
                rows.append(dict(name=name, split=f"{split}-{data.REGION_NAMES[r]}", **sr))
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
