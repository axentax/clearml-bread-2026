"""架空のパン製造シミュレーション。

実際に焼く代わりに、製造条件から個体ごとの品質を計算して CSV と画像を出す。
ClearML は使わない。ここで作ったデータが学習Task の入力になる。

出力:
  data/batches.csv   1行=1バッチ。製造条件と歩留まり
  data/loaves.csv    1行=パン1個。品質と画像パス
  data/images/*.png  断面画像と焼き色の分布画像
"""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

SEED = 0
N_BATCHES = 40
N_LOAVES = 5
FLOUR_G = 300.0

OUT = Path(__file__).parent / "data"
IMG = OUT / "images"

# 製造条件の範囲（x-進め方.md の表）
RANGES = {
    "water_pct": (60.0, 75.0),
    "salt_pct": (1.5, 2.5),
    "yeast_pct": (0.5, 1.5),
    "proof_min": (60.0, 120.0),
    "proof_temp_c": (25.0, 32.0),
    "bake_temp_c": (180.0, 240.0),
    "bake_min": (15.0, 35.0),
}

# 合格とみなす範囲。4項目すべてが範囲に入り、焦げていなければ合格。
# 条件を一様乱数で振ったときに歩留まりが 7〜8 割になるよう、各項目の上下 4% を外す線にした。
# 焼き色の上限側は BURNT_AT（焦げ）が先に効くので、PASS 側の上限は実質使われない。
PASS = {
    "rise_ratio": (1.41, 2.50),
    "crust_hardness": (31.0, 81.0),
    "crumb_softness": (27.0, 81.0),
    "browning": (14.0, 95.0),
}
BURNT_AT = 88.0


def bake(cond, rng):
    """製造条件1組から、パン1個の品質を出す。個体差は乱数で与える。"""
    water, salt = cond["water_pct"], cond["salt_pct"]
    yeast, pmin, ptemp = cond["yeast_pct"], cond["proof_min"], cond["proof_temp_c"]
    btemp, bmin = cond["bake_temp_c"], cond["bake_min"]

    # 発酵の進み具合。イーストと時間と温度で進み、塩で抑えられる
    proof = (
        (yeast / 1.0)
        * (pmin / 90.0)
        * np.exp((ptemp - 28.5) / 7.0)
        * (2.0 / (1.0 + salt))
    )
    proof *= rng.normal(1.0, 0.15)

    # 膨らみ。水分が多いほど伸びるが、発酵が進みすぎると潰れる
    water_f = 1.0 + (water - 67.5) / 90.0
    rise = 1.0 + 1.55 * np.tanh(1.15 * proof) * water_f
    rise += rng.normal(0.0, 0.085)

    # 焼き色。温度と時間で進む（メイラード反応のつもり）
    browning = 62.0 * ((btemp - 165.0) / 55.0) ** 1.15 * (bmin / 25.0) ** 0.75
    browning += rng.normal(0.0, 5.5)
    browning = float(np.clip(browning, 0.0, 100.0))

    # 外皮の硬さ。焼き色と焼成時間で硬くなり、水分で和らぐ
    crust = 34.0 + 0.42 * browning + 0.75 * (bmin - 25.0) - 1.15 * (water - 67.5)
    crust += rng.normal(0.0, 5.0)

    # 内側の柔らかさ。水分と膨らみで柔らかく、焼きすぎで失われる
    soft = 52.0 + 1.9 * (water - 67.5) + 21.0 * (rise - 1.95) - 0.38 * (browning - 55.0)
    soft += rng.normal(0.0, 5.5)

    # 重量。生地を等分し、焼成で水分が飛んだぶん減る
    dough = FLOUR_G * (1.0 + (water + salt + yeast) / 100.0) / N_LOAVES
    loss = 0.085 + 0.0016 * (bmin - 25.0) + 0.00045 * (btemp - 210.0)
    weight = dough * (1.0 - loss) * rng.normal(1.0, 0.025)

    is_burnt = browning >= BURNT_AT
    q = {
        "weight_g": round(float(weight), 1),
        "rise_ratio": round(float(rise), 3),
        "crust_hardness": round(float(crust), 1),
        "crumb_softness": round(float(soft), 1),
        "browning": round(browning, 1),
        "is_burnt": int(is_burnt),
    }
    in_range = all(lo <= q[k] <= hi for k, (lo, hi) in PASS.items())
    q["is_pass"] = int(in_range and not is_burnt)
    return q


def _loaf_mask(n, rise):
    """丸パンの形。底は平らで、上は膨らみに応じたドームになる。"""
    yy, xx = np.mgrid[0:n, 0:n]
    base = 0.82 * n                        # 底の高さ
    rx = 0.40 * n                          # 横幅は焼き型で決まるので固定
    ry = (0.24 + 0.15 * (rise - 1.4)) * n  # 高さは膨らみ次第
    X = (xx - n / 2) / rx
    Y = (base - yy) / ry
    inside = (np.abs(X) ** 2.3 + np.clip(Y, 0, None) ** 2.6 <= 1.0) & (Y >= 0)
    return inside, X, Y


def cross_image(q, rng, path):
    """断面画像。高さが膨らみ、外皮の色と厚みが焼き色と硬さ、気泡が内側を表す。"""
    n = 192
    inside, X, Y = _loaf_mask(n, q["rise_ratio"])
    yy, xx = np.mgrid[0:n, 0:n]

    img = np.full((n, n, 3), 255.0)

    # 中身。柔らかいほど白く、詰まっているほど黄色く沈む
    t = np.clip(q["crumb_softness"] / 100.0, 0, 1)
    crumb = np.array([214 + 24 * t, 198 + 26 * t, 166 + 28 * t])
    img[inside] = crumb

    # 気泡。膨らみが大きいほど多く、大きくなる。外皮際は細かい
    n_bubble = int(30 + 70 * (q["rise_ratio"] - 1.4))
    size = min(2.2 + 2.6 * (q["rise_ratio"] - 1.4), 5.2)
    ys, xs = np.nonzero(inside)
    for _ in range(max(n_bubble, 0)):
        k = rng.integers(len(ys))
        cy, cx = ys[k], xs[k]
        edge = min(1.0, np.hypot(X[cy, cx], Y[cy, cx]))
        rad = max(rng.normal(size, size * 0.35) * (1.1 - 0.55 * edge), 1.0)
        img[inside & (np.hypot(xx - cx, yy - cy) < rad)] = crumb * 0.80

    # 外皮。焼き色が濃いほど暗く、硬いほど厚い
    b = np.clip(q["browning"] / 100.0, 0, 1)
    crust = np.array([228 - 150 * b, 180 - 140 * b, 128 - 110 * b])
    crust_px = int(3 + 0.055 * q["crust_hardness"])
    shrunk, _, _ = _loaf_mask(n - 2 * crust_px, q["rise_ratio"])
    pad = np.zeros((n, n), dtype=bool)
    pad[2 * crust_px:, crust_px:n - crust_px] = shrunk
    img[inside & ~pad] = crust

    # クープ。上面の切り込みが膨らみのぶん開く
    notch = np.abs(xx - n / 2 - 0.35 * (yy - 0.42 * n)) < 1.5 + 4 * (q["rise_ratio"] - 1.4)
    img[inside & notch & (Y > 0.55)] = crust

    img[inside] += rng.normal(0, 4, img.shape)[inside]
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)


def browning_image(q, rng, path):
    """焼き色の分布画像。上から見た図。外周とクープの縁が先に色づく。"""
    n = 192
    yy, xx = np.mgrid[0:n, 0:n]
    X = (xx - n / 2) / (0.40 * n)
    Y = (yy - n / 2) / (0.36 * n)
    r = np.hypot(X, Y)
    inside = r <= 1.0

    level = q["browning"] / 100.0
    v = level * (0.5 + 0.8 * r)

    # クープ2本。縁が立って濃くなり、開いた内側は淡い
    for off in (-0.28, 0.28):
        d = np.abs(X * 0.72 + Y * 0.69 - off)
        v[d < 0.055] -= 0.22 * level
        v[(d >= 0.055) & (d < 0.10)] += 0.30 * level

    v += rng.normal(0, 0.035, v.shape)

    if q["is_burnt"]:
        for _ in range(rng.integers(3, 9)):
            cy, cx = rng.uniform(0.3, 0.7, 2) * n
            d = np.hypot(xx - cx, yy - cy) / rng.uniform(8, 18)
            v += 0.5 * np.exp(-(d ** 2))

    v = np.clip(v, 0, 1.4)
    rgb = np.stack([250 - 150 * v, 228 - 192 * v, 195 - 188 * v], axis=-1)
    rgb[~inside] = 255
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(path)


def main():
    # 品質と画像で乱数を分ける。描画を変えてもデータが変わらないようにするため
    rng = np.random.default_rng(SEED)
    img_rng = np.random.default_rng(SEED + 1000)
    IMG.mkdir(parents=True, exist_ok=True)

    batches, loaves = [], []
    for b in range(1, N_BATCHES + 1):
        batch_id = f"B{b:03d}"
        cond = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in RANGES.items()}

        n_pass = 0
        for i in range(1, N_LOAVES + 1):
            loaf_id = f"{batch_id}-{i:02d}"
            q = bake(cond, rng)
            n_pass += q["is_pass"]

            cross = IMG / f"{loaf_id}_cross.png"
            brown = IMG / f"{loaf_id}_browning.png"
            cross_image(q, img_rng, cross)
            browning_image(q, img_rng, brown)

            loaves.append(
                {
                    "loaf_id": loaf_id,
                    "batch_id": batch_id,
                    **q,
                    "cross_img": f"images/{cross.name}",
                    "browning_img": f"images/{brown.name}",
                }
            )

        batches.append(
            {
                "batch_id": batch_id,
                **{k: round(v, 2) for k, v in cond.items()},
                "n_loaves": N_LOAVES,
                "yield_rate": round(n_pass / N_LOAVES, 3),
            }
        )

    for name, rows in (("batches.csv", batches), ("loaves.csv", loaves)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    total = sum(r["is_pass"] for r in loaves)
    print(f"batches={len(batches)} loaves={len(loaves)} pass={total} "
          f"yield={total / len(loaves):.1%}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
