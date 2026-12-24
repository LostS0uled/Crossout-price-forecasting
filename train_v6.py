import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Tables", "crossout_1year_6h.csv")
CRAFT_DATA_PATH = os.path.join(BASE_DIR, "craft_data.json")
OUT_PATH = os.path.join(BASE_DIR, "crossout_model_multi_v6.joblib")

HORIZONS = {"6h": 1, "3d": 12, "7d": 28}
WORKBENCH_FEES = {1: 0.0, 2: 3.0, 3: 3.0, 4: 6.0, 5: 15.0, 6: 75.0, 7: 0.0}
RESOURCE_IDS = {
    1424, 1425, 1426, 1427, 1428, 1429, 1430, 1431,
    1432, 1433, 1434, 1435, 1436, 1437, 1438, 1439,
    1440, 1441, 1442, 1443,
}

print("1. Загружаем 6-часовой архив и справочник рецептов...")
df = pd.read_csv(DATA_PATH, sep=";")
df["dt"] = pd.to_datetime(df["datetime"])
df = df.sort_values(["item_id", "dt"]).reset_index(drop=True)
df = df[(df["sell_price"] > 0) & (df["buy_price"] > 0)].copy()

with open(CRAFT_DATA_PATH, "r", encoding="utf-8") as f:
    craft_bundle = json.load(f)
items_meta = craft_bundle["items"]
recipes_db = craft_bundle["recipes"]

g = df.groupby("item_id")
df["real_buy_base"] = g["buy_price"].transform(lambda x: x.rolling(4, min_periods=1).median())
df["real_sell_base"] = g["sell_price"].transform(lambda x: x.rolling(4, min_periods=1).median())

res_set_all = {
    int(k) for k, m in items_meta.items()
    if int(k) in RESOURCE_IDS or int(m.get("large_size", 1) or 1) > 1
}

meta_unit_lookup = {}
for k, m in items_meta.items():
    iid = int(k)
    val_meta = float(m.get("real_buy_base", 0) or m.get("real_sell_base", 0) or 0)
    if val_meta > 0:
        meta_unit_lookup[iid] = val_meta

# Автокалибровка делителя для исторического CSV по эталонной цене 1 ед. из craft_data.json
res_div_by_id = {}
for iid in res_set_all:
    sub = df.loc[df["item_id"] == iid, "real_buy_base"]
    meta_u = meta_unit_lookup.get(iid, 0.0)
    if not sub.empty and meta_u > 0:
        med_val = float(sub.median())
        ratio = med_val / meta_u
        best_div = min((1.0, 10.0, 100.0, 1000.0), key=lambda d: abs(ratio - d))
        res_div_by_id[iid] = best_div if 0.4 <= (ratio / best_div) <= 2.5 else 100.0
    else:
        res_div_by_id[iid] = 100.0

is_res = df["item_id"].isin(res_set_all)
res_div = df["item_id"].map(res_div_by_id).fillna(100.0)
div_series = np.where(~is_res, 1.0, res_div)
df["unit_buy_for_craft"] = df["real_buy_base"] / div_series

craftable_set = {
    int(k) for k, m in items_meta.items()
    if (int(m.get("craftable", 0)) == 1 or int(m.get("requires_workpiece", 0)) == 1)
    and int(k) not in res_set_all
    and k in recipes_db
}
rarity_map = {int(k): int(m.get("rarity_id", 0)) for k, m in items_meta.items()}
res_amt_map = {int(k): max(1, int(m.get("result_amount", 1) or 1)) for k, m in items_meta.items()}

recipes_int = {}
for k, v in recipes_db.items():
    clean_ings = []
    for ing in v:
        c_id = int(ing["item_id"])
        q = float(ing["qty"])
        clean_ings.append((c_id, q))
    recipes_int[int(k)] = clean_ings

print("2. Считаем историческую себестоимость крафта (min_craft_cost)...")
craft_cost_records = []
for dt_val, slice_df in df.groupby("dt"):
    price_lookup = dict(meta_unit_lookup)
    for row in slice_df.itertuples():
        iid = int(row.item_id)
        val = float(row.unit_buy_for_craft)
        if val > 0:
            price_lookup[iid] = val

    memo = {}

    def solve_item(iid: int, is_root: bool = True) -> float:
        state = (iid, is_root)
        if state in memo:
            return memo[state]
        buy_u = price_lookup.get(iid, 0.0)
        if iid not in craftable_set:
            memo[state] = buy_u
            return buy_u

        fee = WORKBENCH_FEES.get(rarity_map.get(iid, 0), 0.0)
        batch = fee
        for child_id, qty in recipes_int.get(iid, []):
            c_u = solve_item(child_id, is_root=False)
            if c_u <= 0:
                memo[state] = buy_u
                return buy_u
            batch += c_u * qty

        craft_u = batch / res_amt_map.get(iid, 1)
        ans = craft_u if (is_root or buy_u <= 0 or craft_u < buy_u) else buy_u
        memo[state] = ans
        return ans

    for iid in slice_df["item_id"].values:
        c_cost = solve_item(int(iid), is_root=True) if int(iid) in craftable_set else np.nan
        craft_cost_records.append((dt_val, iid, c_cost))

df_craft = pd.DataFrame(craft_cost_records, columns=["dt", "item_id", "min_craft_cost"])
df = df.merge(df_craft, on=["dt", "item_id"], how="left")

df["is_craftable_flag"] = df["item_id"].isin(craftable_set).astype(int)
df["craft_spread_pct"] = ((df["real_sell_base"] - df["min_craft_cost"]) / df["min_craft_cost"]).clip(-0.8, 3.0)

print("3. Генерируем базовые признаки + признаки ликвидности стакана...")
g = df.groupby("item_id")
for col in ["sell_price", "buy_price"]:
    df[f"{col}_lag1"] = g[col].shift(1)
    df[f"{col}_lag4"] = g[col].shift(4)
    df[f"{col}_lag28"] = g[col].shift(28)

    df[f"{col}_pct_6h"] = (df[col] - df[f"{col}_lag1"]) / df[f"{col}_lag1"]
    df[f"{col}_pct_24h"] = (df[col] - df[f"{col}_lag4"]) / df[f"{col}_lag4"]
    df[f"{col}_pct_7d"] = (df[col] - df[f"{col}_lag28"]) / df[f"{col}_lag28"]

    mean_24h = g[col].transform(lambda x: x.rolling(4, min_periods=1).mean())
    df[f"{col}_to_mean24h"] = df[col] / mean_24h

df["buy_spike_pct"] = (df["buy_price"] - df["real_buy_base"]) / df["real_buy_base"]
df["sell_drop_pct"] = (df["sell_price"] - df["real_sell_base"]) / df["real_sell_base"]

total_depth = df["sell_offers"].fillna(0) + df["buy_orders"].fillna(0)
df["total_depth_log"] = np.log1p(total_depth)
df["order_imbalance"] = (df["buy_orders"].fillna(0) - df["sell_offers"].fillna(0)) / (total_depth + 1.0)
df["illiquidity_impact_6h"] = df["sell_price_pct_6h"].abs() / np.log(total_depth + 2.0)
df["sell_offers_chg_6h"] = g["sell_offers"].pct_change(1).fillna(0).clip(-2, 5)
df["buy_orders_chg_6h"] = g["buy_orders"].pct_change(1).fillna(0).clip(-2, 5)
df["confirmed_momentum_6h"] = df["sell_price_pct_6h"] * df["order_imbalance"]

BASE_FEATURES = [
    "hour", "day_of_week", "is_weekend", "rarity_id", "category_id", "craftable",
    "sell_price", "buy_price", "real_buy_base", "buy_spike_pct", "real_sell_base", "sell_drop_pct",
    "sell_offers", "buy_orders", "spread", "spread_pct", "orders_ratio", "net_margin",
    "sell_price_pct_6h", "sell_price_pct_24h", "sell_price_pct_7d", "sell_price_to_mean24h",
    "buy_price_pct_6h", "buy_price_pct_24h", "buy_price_pct_7d", "buy_price_to_mean24h",
]

BOOK_FEATURES = [
    "total_depth_log",
    "order_imbalance",
    "illiquidity_impact_6h",
    "sell_offers_chg_6h",
    "buy_orders_chg_6h",
    "confirmed_momentum_6h",
]

CRAFT_FEATURES = [
    "min_craft_cost",
    "craft_spread_pct",
    "is_craftable_flag",
]

FEATURES_BY_HORIZON = {
    "6h": BASE_FEATURES + BOOK_FEATURES,
    "3d": BASE_FEATURES + BOOK_FEATURES + CRAFT_FEATURES,
    "7d": BASE_FEATURES + BOOK_FEATURES + CRAFT_FEATURES,
}

TARGET_BOUNDS = {
    "6h": (-0.20, 0.20),
    "3d": (-0.25, 0.25),
    "7d": (-0.30, 0.30),
}

models_bundle = {}
print("4. Обучаем финальные модели v6 по всем 3 горизонтам...")

for label, steps in HORIZONS.items():
    temp = df.copy()
    temp["future_sell"] = g["sell_price"].shift(-steps)
    temp["future_buy"] = g["buy_price"].shift(-steps)

    temp["target_sell_pct"] = (temp["future_sell"] - temp["sell_price"]) / temp["sell_price"]
    temp["target_buy_pct"] = (temp["future_buy"] - temp["buy_price"]) / temp["buy_price"]

    clean = temp.dropna(subset=["sell_price_lag28", "buy_price_lag28", "future_sell", "future_buy"]).copy()

    low_b, high_b = TARGET_BOUNDS[label]
    clean = clean[
        clean["target_sell_pct"].between(low_b, high_b)
        & clean["target_buy_pct"].between(low_b, high_b)
    ]

    feats = FEATURES_BY_HORIZON[label]

    m_sell = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.04,
        max_depth=6,
        l2_regularization=1.0,
        categorical_features=["hour", "rarity_id", "category_id"],
        random_state=42,
    )
    m_sell.fit(clean[feats], clean["target_sell_pct"])

    m_buy = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.04,
        max_depth=6,
        l2_regularization=1.0,
        categorical_features=["hour", "rarity_id", "category_id"],
        random_state=42,
    )
    m_buy.fit(clean[feats], clean["target_buy_pct"])

    models_bundle[label] = {"sell": m_sell, "buy": m_buy}
    print(f"Горизонт [{label}] обучен (строк: {len(clean)}, признаков: {len(feats)}).")

all_unique_features = list(dict.fromkeys(BASE_FEATURES + BOOK_FEATURES + CRAFT_FEATURES))

joblib.dump(
    {
        "version": "v6",
        "models": models_bundle,
        "features": all_unique_features,
        "features_by_horizon": FEATURES_BY_HORIZON,
    },
    OUT_PATH,
)
print(f"\nГотово! Модель v6 успешно сохранена в: {OUT_PATH}")
