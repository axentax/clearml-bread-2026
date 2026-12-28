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
N_BATCHES = 20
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
PASS = {
    "rise_ratio": (1.47, 2.43),
    "crust_hardness": (32.5, 79.0),
    "crumb_softness": (29.5, 79.0),
    "browning": (15.0, 90.0),
}
BURNT_AT = 92.0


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
    proof *= rng.normal(1.0, 0.06)

    # 膨らみ。水分が多いほど伸びるが、発酵が進みすぎると潰れる
    water_f = 1.0 + (water - 67.5) / 90.0
    rise = 1.0 + 1.55 * np.tanh(1.15 * proof) * water_f
    rise += rng.normal(0.0, 0.035)

    # 焼き色。温度と時間で進む（メイラード反応のつもり）
    browning = 62.0 * ((btemp - 165.0) / 55.0) ** 1.15 * (bmin / 25.0) ** 0.75
    browning += rng.normal(0.0, 2.2)
    browning = float(np.clip(browning, 0.0, 100.0))

    # 外皮の硬さ。焼き色と焼成時間で硬くなり、水分で和らぐ
    crust = 34.0 + 0.42 * browning + 0.75 * (bmin - 25.0) - 1.15 * (water - 67.5)
    crust += rng.normal(0.0, 2.0)

    # 内側の柔らかさ。水分と膨らみで柔らかく、焼きすぎで失われる
    soft = 52.0 + 1.9 * (water - 67.5) + 21.0 * (rise - 1.95) - 0.38 * (browning - 55.0)
    soft += rng.normal(0.0, 2.3)

    # 重量。生地を等分し、焼成で水分が飛んだぶん減る
    dough = FLOUR_G * (1.0 + (water + salt + yeast) / 100.0) / N_LOAVES
    loss = 0.085 + 0.0016 * (bmin - 25.0) + 0.00045 * (btemp - 210.0)
    weight = dough * (1.0 - loss) * rng.normal(1.0, 0.012)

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


def cross_image(q, rng, path):
    """断面画像。気泡の数と大きさが膨らみ、外周の色と厚みが外皮を表す。"""
    n = 192
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(xx - n / 2, yy - n / 2) / (n / 2)

    crumb = 232 - 0.55 * q["crumb_softness"]  # 柔らかいほど白っぽい
    img = np.full((n, n), crumb, dtype=float)

    # 気泡。膨らみが大きいほど多く、大きくなる
    n_bubble = int(28 + 62 * (q["rise_ratio"] - 1.4))
    size = 2.4 + 3.6 * (q["rise_ratio"] - 1.4)
    for _ in range(max(n_bubble, 0)):
        cy, cx = rng.uniform(0.18, 0.82, 2) * n
        rad = max(rng.normal(size, size * 0.4), 1.0)
        img[np.hypot(xx - cx, yy - cy) < rad] = crumb - 55

    # 外皮。焼き色が濃いほど暗く、硬いほど厚い
    thick = 0.055 + 0.0022 * q["crust_hardness"]
    img[r > 1.0 - thick] = 190 - 1.55 * q["browning"]
    img[r > 1.0] = 255

    img += rng.normal(0, 4, img.shape)
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)


def browning_image(q, rng, path):
    """焼き色の分布画像。中心から外周に向かって濃くなる。焦げは黒い斑点で出す。"""
    n = 192
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(xx - n / 2, yy - n / 2) / (n / 2)

    level = q["browning"] / 100.0
    v = np.clip(level * (0.55 + 0.75 * r), 0, 1.35)
    v += rng.normal(0, 0.03, v.shape)

    if q["is_burnt"]:
        for _ in range(rng.integers(3, 9)):
            cy, cx = rng.uniform(0.25, 0.75, 2) * n
            v[np.hypot(xx - cx, yy - cy) < rng.uniform(6, 16)] += 0.45

    v = np.clip(v, 0, 1.4)
    rgb = np.stack(
        [250 - 150 * v, 225 - 190 * v, 190 - 185 * v], axis=-1  # 白 → こげ茶
    )
    rgb[r > 1.0] = 255
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(path)


def main():
    rng = np.random.default_rng(SEED)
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
            cross_image(q, rng, cross)
            browning_image(q, rng, brown)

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
