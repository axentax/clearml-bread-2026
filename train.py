"""製造データから合否を予測するモデルを学習する。

1回の実行が ClearML の Task 1件になる。記録する項目は
../x-学習Taskの記録項目.md で決めたとおり。

入力:
  data/batches.csv   製造条件7項目。これが特徴量
  data/loaves.csv    個体ごとの is_pass。これが正解ラベル
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from clearml import Task
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import GroupKFold

DATA = Path(__file__).parent / "data"

# 製造条件7項目。品質項目は is_pass の計算元なので特徴量に入れない
FEATURES = [
    "water_pct",
    "salt_pct",
    "yeast_pct",
    "proof_min",
    "proof_temp_c",
    "bake_temp_c",
    "bake_min",
]

# --- ClearML: Task を作る。この時点では中身は空で、走りながら埋まる ---
task = Task.init(
    project_name="カリっとフワっとパン",
    task_name="合否の分類 — RandomForest",
    task_type=Task.TaskTypes.training,
    output_uri=True,  # モデルを fileserver に上げる
)
logger = task.get_logger()

# --- ClearML: Hyperparameters。connect した dict が UI に出て、UI 側から上書きもできる ---
params = {
    "n_estimators_sweep": [10, 20, 50, 100, 200],
    "max_depth": 6,
    "n_splits": 5,
    "seed": 0,
}
task.connect(params)


def load():
    """バッチの条件を個体に結合して、特徴量・正解・グループを返す。"""
    batches = pd.read_csv(DATA / "batches.csv")
    loaves = pd.read_csv(DATA / "loaves.csv")
    df = loaves.merge(batches[["batch_id"] + FEATURES], on="batch_id")
    return df, df[FEATURES].to_numpy(), df["is_pass"].to_numpy(), df["batch_id"].to_numpy()


def oof_predict(X, y, groups, n_estimators):
    """バッチ単位で分割し、テスト側になったときの予測だけを集める。

    同じバッチが学習側とテスト側に分かれると精度が水増しされるため GroupKFold を使う。
    """
    pred = np.zeros(len(y), dtype=int)
    prob = np.zeros(len(y), dtype=float)
    cv = GroupKFold(n_splits=params["n_splits"])
    for tr, te in cv.split(X, y, groups):
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=params["max_depth"],
            random_state=params["seed"],
        )
        model.fit(X[tr], y[tr])
        pred[te] = model.predict(X[te])
        prob[te] = model.predict_proba(X[te])[:, 1]
    return pred, prob


def main():
    df, X, y, groups = load()
    print(f"個体 {len(y)} 件 / バッチ {len(set(groups))} 件 / 合格 {y.sum()} 件")

    # --- ClearML: Scalars。木の本数を横軸にして精度の推移を折れ線で出す ---
    for n in params["n_estimators_sweep"]:
        pred, prob = oof_predict(X, y, groups, n)
        acc = accuracy_score(y, pred)
        rec = recall_score(y, pred, pos_label=0)  # 不合格を当てられた率
        logger.report_scalar("精度", "正解率", value=acc, iteration=n)
        logger.report_scalar("精度", "不合格の再現率", value=rec, iteration=n)
        print(f"  木 {n:3d} 本: 正解率 {acc:.3f} / 不合格の再現率 {rec:.3f}")

    # 最後の本数を本採用とし、その予測で以降の記録を作る
    n_final = params["n_estimators_sweep"][-1]
    pred, prob = oof_predict(X, y, groups, n_final)

    # 全部「合格」と答えるだけの場合との比較。正解率だけでは騙される点を残す
    logger.report_single_value("正解率", accuracy_score(y, pred))
    logger.report_single_value("不合格の再現率", recall_score(y, pred, pos_label=0))
    logger.report_single_value("全部合格と答えた場合の正解率", y.mean())

    # --- ClearML: Plots その1。混同行列 ---
    cm = confusion_matrix(y, pred)
    logger.report_confusion_matrix(
        "混同行列",
        f"木 {n_final} 本",
        matrix=cm,
        xaxis="予測",
        yaxis="正解",
        xlabels=["不合格", "合格"],
        ylabels=["不合格", "合格"],
    )

    # 全データで学習し直して、特徴量の重要度とモデルを出す
    model = RandomForestClassifier(
        n_estimators=n_final,
        max_depth=params["max_depth"],
        random_state=params["seed"],
    )
    model.fit(X, y)

    # --- ClearML: Plots その2。どの条件が効いたか ---
    logger.report_histogram(
        "特徴量の重要度",
        f"木 {n_final} 本",
        values=model.feature_importances_,
        xlabels=FEATURES,
        xaxis="製造条件",
        yaxis="重要度",
    )

    # --- ClearML: Artifacts。個体ごとの予測明細 ---
    detail = df[["loaf_id", "batch_id"]].copy()
    detail["y_true"] = y
    detail["y_pred"] = pred
    detail["p_pass"] = prob.round(3)
    detail["hit"] = (y == pred).astype(int)
    task.upload_artifact("予測明細", detail)

    # --- ClearML: Debug Samples。外した個体の断面画像 ---
    missed = df[y != pred]
    for _, row in missed.head(12).iterrows():
        path = DATA / row["cross_img"]
        if path.exists():
            logger.report_image(
                "外した個体",
                row["loaf_id"],
                iteration=0,
                local_path=str(path),
            )
    print(f"外した個体 {len(missed)} 件（うち最大12件を Debug Samples に送った）")

    # --- ClearML: Models。joblib.dump を ClearML が拾って Task に紐づける ---
    joblib.dump(model, Path(__file__).parent / "model.pkl")

    task.close()
    print("完了。UI の Task を確認する")


if __name__ == "__main__":
    main()
