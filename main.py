from datetime import datetime, timedelta, timezone
import json
import os
import re
import joblib
import numpy as np
import pandas as pd
import requests

URL = 'https://crossoutcore.ru'
HEADERS = {
    'accept': 'text/x-component',
    'content-type': 'text/plain;charset=UTF-8',
    'next-action': '408474870e141dca918d8ac4e0bcf487654c081bf0',
    'origin': 'https://crossoutcore.ru',
    'referer': 'https://crossoutcore.ru',
    'user-agent': (
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    ),
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_SUBDIR_PATH = os.path.join(
    BASE_DIR, 'Model_verisons', 'crossout_model_multi_v6.joblib'
)
MODEL_ROOT_PATH = os.path.join(BASE_DIR, 'crossout_model_multi_v6.joblib')
MODEL_PATH = (
    MODEL_SUBDIR_PATH if os.path.exists(MODEL_SUBDIR_PATH) else MODEL_ROOT_PATH
)

CRAFT_DATA_PATH = os.path.join(BASE_DIR, 'craft_data.json')

TABLES_DIR = os.path.join(BASE_DIR, 'Tables')
DATA_OUT_DIR = TABLES_DIR if os.path.isdir(TABLES_DIR) else BASE_DIR
JOURNAL_PATH = os.path.join(DATA_OUT_DIR, 'predictions_journal.csv')
XLSX_PATH = os.path.join(DATA_OUT_DIR, 'predictions_journal.xlsx')

WORKBENCH_FEES = {1: 0.0, 2: 3.0, 3: 3.0, 4: 6.0, 5: 15.0, 6: 75.0, 7: 0.0}
RESOURCE_IDS = {
    1424, 1425, 1426, 1427, 1428, 1429, 1430, 1431,
    1432, 1433, 1434, 1435, 1436, 1437, 1438, 1439,
    1440, 1441, 1442, 1443,
}


def _normalize_resource_unit_price(api_val: float, meta_unit_val: float) -> float:
    """Подбирает точный делитель (1, 10, 100, 1000) с проверкой отклонения от эталона."""
    if meta_unit_val > 0 and api_val > 0:
        ratio = api_val / meta_unit_val
        best_div = min((1.0, 10.0, 100.0, 1000.0), key=lambda d: abs(ratio - d))
        unit_candidate = api_val / best_div
        if 0.4 * meta_unit_val <= unit_candidate <= 2.5 * meta_unit_val:
            return unit_candidate
        return meta_unit_val
    return 0.0


def compute_live_craft_costs(latest_all_df: pd.DataFrame) -> pd.DataFrame:
    """Рекурсивно считает минимальную себестоимость крафта по ордерам на покупку (real_buy_base)."""
    if not os.path.exists(CRAFT_DATA_PATH):
        latest_all_df['min_craft_cost'] = np.nan
        latest_all_df['craft_spread_pct'] = np.nan
        latest_all_df['is_craftable_flag'] = latest_all_df['craftable'].astype(int)
        return latest_all_df

    with open(CRAFT_DATA_PATH, 'r', encoding='utf-8') as f:
        craft_bundle = json.load(f)

    items_meta = craft_bundle['items']
    recipes_db = craft_bundle['recipes']

    res_set_all = {
        int(k) for k, m in items_meta.items()
        if int(k) in RESOURCE_IDS or int(m.get('large_size', 1) or 1) > 1
    }

    meta_unit_lookup = {}
    price_lookup = {}
    for k, m in items_meta.items():
        iid = int(k)
        val_meta = float(m.get('real_buy_base', 0) or m.get('real_sell_base', 0) or 0)
        if val_meta > 0:
            meta_unit_lookup[iid] = val_meta
            price_lookup[iid] = val_meta

    for row in latest_all_df.itertuples():
        iid = int(row.item_id)
        val = float(row.real_buy_base)
        if val <= 0:
            continue
        if iid in res_set_all:
            unit_p = _normalize_resource_unit_price(val, meta_unit_lookup.get(iid, 0.0))
            if unit_p > 0:
                price_lookup[iid] = unit_p
        else:
            price_lookup[iid] = val

    craftable_set = {
        int(k) for k, m in items_meta.items()
        if (int(m.get('craftable', 0)) == 1 or int(m.get('requires_workpiece', 0)) == 1)
        and int(k) not in res_set_all
        and k in recipes_db
    }
    rarity_map = {int(k): int(m.get('rarity_id', 0)) for k, m in items_meta.items()}
    res_amt_map = {int(k): max(1, int(m.get('result_amount', 1) or 1)) for k, m in items_meta.items()}

    recipes_int = {}
    for k, v in recipes_db.items():
        clean_ings = []
        for ing in v:
            c_id = int(ing['item_id'])
            q = float(ing['qty'])
            clean_ings.append((c_id, q))
        recipes_int[int(k)] = clean_ings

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

    costs = []
    flags = []
    for iid in latest_all_df['item_id'].values:
        iid_int = int(iid)
        if iid_int in craftable_set:
            c_val = solve_item(iid_int, is_root=True)
            costs.append(round(c_val, 2) if c_val > 0 else np.nan)
            flags.append(1)
        else:
            costs.append(np.nan)
            flags.append(0)

    latest_all_df['min_craft_cost'] = costs
    latest_all_df['is_craftable_flag'] = flags
    latest_all_df['craft_spread_pct'] = (
        (latest_all_df['real_sell_base'] - latest_all_df['min_craft_cost'])
        / latest_all_df['min_craft_cost']
    ).clip(-0.8, 3.0)
    return latest_all_df


def run_live_cycle():
    print(f'1. Загружаем мультигоризонтные модели v6 из: {MODEL_PATH}')
    bundle = joblib.load(MODEL_PATH)
    models = bundle['models']
    features_by_horizon = bundle.get('features_by_horizon')
    fallback_features = bundle['features']

    recipe_ing_ids = set()
    if os.path.exists(CRAFT_DATA_PATH):
        with open(CRAFT_DATA_PATH, 'r', encoding='utf-8') as f:
            _cb = json.load(f)
        for _ings in _cb.get('recipes', {}).values():
            for _ing in _ings:
                recipe_ing_ids.add(int(_ing['item_id']))

    print('2. Получаем актуальный список предметов и компонентов для крафта...')
    html = requests.get(
        URL, headers={'user-agent': HEADERS['user-agent']}
    ).text
    items_raw = re.findall(
        r'\\"id\\":(\d+),\\"name\\":\\"([^"\\]+)\\",\\"rarityId\\":(\d+),\\"factionId\\":(?:\d+|null),\\"categoryId\\":(\d+),\\"typeId\\":(\d+|null),.*?,\\"craftable\\":(\d+)',
        html,
    )

    all_items = {}
    target_ids = set()

    for item_id, name, rarity, category, type_id, craftable in items_raw:
        iid = int(item_id)
        r_id, c_id = int(rarity), int(category)
        t_id = int(type_id) if type_id != 'null' else -1

        is_target = r_id >= 4 and (c_id in {1, 2, 3} or (c_id == 4 and t_id == 3))
        is_craft_component = (
            (iid in recipe_ing_ids)
            or (iid in RESOURCE_IDS)
            or (r_id == 0)
            or (c_id == 8)
            or (c_id in {1, 2, 3, 4} and r_id in {1, 2, 3})
        )

        if is_target or is_craft_component:
            all_items[iid] = {
                'name': name,
                'rarity_id': r_id,
                'category_id': c_id,
                'craftable': int(craftable),
            }
            if is_target:
                target_ids.add(iid)

    all_ids = list(all_items.keys())
    print(f'   Всего к опросу: {len(all_ids)} поз. (целевых: {len(target_ids)}, компонентов: {len(all_ids) - len(target_ids)})')

    print('3. Скачиваем последние 8 дней с шагом 6ч...')
    rows = []
    batch_size = 25
    for i in range(0, len(all_ids), batch_size):
        batch_ids = all_ids[i: i + batch_size]
        payload = json.dumps(
            [{'itemIds': batch_ids, 'days': 8, 'aggregationMinutes': 360}]
        )
        resp = requests.post(URL, headers=HEADERS, data=payload)

        for line in resp.text.splitlines():
            if line.startswith('1:'):
                data_dict = json.loads(line[2:])
                for str_id, history in data_dict.items():
                    item_id = int(str_id)
                    meta = all_items.get(item_id)
                    if not meta or not history:
                        continue
                    for point in history:
                        dt = datetime.fromtimestamp(point['t'], tz=timezone.utc)
                        s_val = float(point.get('s', 0))
                        b_val = float(point.get('b', 0))
                        so_val = int(point.get('so', 0))
                        bo_val = int(point.get('bo', 0))
                        spread = round(s_val - b_val, 2)
                        rows.append({
                            'dt': dt,
                            'hour': dt.hour,
                            'day_of_week': dt.weekday(),
                            'is_weekend': int(dt.weekday() >= 5),
                            'item_id': item_id,
                            'name': meta['name'],
                            'rarity_id': meta['rarity_id'],
                            'category_id': meta['category_id'],
                            'craftable': meta['craftable'],
                            'sell_price': s_val,
                            'buy_price': b_val,
                            'sell_offers': so_val,
                            'buy_orders': bo_val,
                            'spread': spread,
                            'spread_pct': round(
                                (spread / s_val * 100) if s_val > 0 else 0, 2
                            ),
                            'orders_ratio': round(bo_val / (so_val + 1), 3),
                            'net_margin': round(s_val * 0.9 - b_val, 2),
                        })

    df = pd.DataFrame(rows)
    df = df[(df['sell_price'] > 0) & (df['buy_price'] > 0)].sort_values(
        ['item_id', 'dt']
    ).reset_index(drop=True)

    g = df.groupby('item_id')
    for col in ['sell_price', 'buy_price']:
        df[f'{col}_lag1'] = g[col].shift(1)
        df[f'{col}_lag4'] = g[col].shift(4)
        df[f'{col}_lag28'] = g[col].shift(28)

        df[f'{col}_pct_6h'] = (df[col] - df[f'{col}_lag1']) / df[f'{col}_lag1']
        df[f'{col}_pct_24h'] = (df[col] - df[f'{col}_lag4']) / df[f'{col}_lag4']
        df[f'{col}_pct_7d'] = (df[col] - df[f'{col}_lag28']) / df[f'{col}_lag28']

        mean_24h = g[col].transform(lambda x: x.rolling(4, min_periods=1).mean())
        df[f'{col}_to_mean24h'] = df[col] / mean_24h

    df['real_buy_base'] = (
        g['buy_price']
        .transform(lambda x: x.rolling(4, min_periods=1).median())
        .round(2)
    )
    df['buy_spike_pct'] = (df['buy_price'] - df['real_buy_base']) / df['real_buy_base']

    df['real_sell_base'] = (
        g['sell_price']
        .transform(lambda x: x.rolling(4, min_periods=1).median())
        .round(2)
    )
    df['sell_drop_pct'] = (df['sell_price'] - df['real_sell_base']) / df['real_sell_base']

    total_depth = df['sell_offers'].fillna(0) + df['buy_orders'].fillna(0)
    df['total_depth_log'] = np.log1p(total_depth)
    df['order_imbalance'] = (df['buy_orders'].fillna(0) - df['sell_offers'].fillna(0)) / (total_depth + 1.0)
    df['illiquidity_impact_6h'] = df['sell_price_pct_6h'].abs() / np.log(total_depth + 2.0)
    df['sell_offers_chg_6h'] = g['sell_offers'].pct_change(1).fillna(0).clip(-2, 5)
    df['buy_orders_chg_6h'] = g['buy_orders'].pct_change(1).fillna(0).clip(-2, 5)
    df['confirmed_momentum_6h'] = df['sell_price_pct_6h'] * df['order_imbalance']

    latest_all = df.groupby('item_id').tail(1).copy()
    latest_all = compute_live_craft_costs(latest_all)

    latest_df = (
        latest_all[latest_all['item_id'].isin(target_ids)]
        .dropna(subset=['sell_price_lag28', 'buy_price_lag28'])
        .copy()
    )

    msk_tz = timezone(timedelta(hours=3))
    now_msk = datetime.now(msk_tz)
    now_str = now_msk.strftime('%Y-%m-%d %H:%M')

    t_6h_str = (now_msk + timedelta(hours=6)).strftime('%Y-%m-%d %H:%M')
    t_3d_str = (now_msk + timedelta(days=3)).strftime('%Y-%m-%d %H:%M')
    t_7d_str = (now_msk + timedelta(days=7)).strftime('%Y-%m-%d %H:%M')

    for label in ['6h', '3d', '7d']:
        feats = features_by_horizon[label] if features_by_horizon else fallback_features
        p_sell = models[label]['sell'].predict(latest_df[feats])
        p_buy = models[label]['buy'].predict(latest_df[feats])
        latest_df[f'pred_sell_{label}'] = (
            latest_df['sell_price'] * (1 + p_sell)
        ).round(2)
        latest_df[f'pred_buy_{label}'] = (
            latest_df['buy_price'] * (1 + p_buy)
        ).round(2)
        latest_df[f'profit_{label}'] = (
            latest_df[f'pred_sell_{label}'] * 0.9 - latest_df['real_buy_base']
        ).round(2)

    buy_spike_display = (latest_df['buy_spike_pct'] * 100).round(2)
    sell_drop_display = (latest_df['sell_drop_pct'] * 100).round(2)

    latest_df['is_clean_signal'] = (
        (latest_df['sell_offers'] >= 10)
        & (latest_df['buy_orders'] >= 6)
        & (buy_spike_display.abs() <= 5.0)
        & (latest_df['profit_3d'] > 0)
    ).astype(int)

    craft_profit_now = (
        latest_df['real_sell_base'] * 0.9 - latest_df['min_craft_cost']
    ).round(2)

    current_sell_map = dict(zip(latest_df['item_id'], latest_df['sell_price']))

    if os.path.exists(JOURNAL_PATH):
        journal = pd.read_csv(JOURNAL_PATH, sep=';', decimal=',')
        for label in ['6h', '3d', '7d']:
            act_col = f'actual_sell_{label}'
            err_col = f'err_sell_{label}_pct'
            targ_col = f'target_{label}'
            pred_col = f'pred_sell_{label}'

            if act_col in journal.columns:
                journal[act_col] = pd.to_numeric(journal[act_col], errors='coerce')
                journal[err_col] = pd.to_numeric(journal[err_col], errors='coerce')

                mask = (journal[act_col].isna()) & (journal[targ_col] <= now_str)
                if mask.any():
                    journal.loc[mask, act_col] = journal.loc[mask, 'item_id'].map(
                        current_sell_map
                    )
                    journal.loc[mask, err_col] = (
                        (
                            (journal.loc[mask, pred_col] - journal.loc[mask, act_col]).abs()
                            / journal.loc[mask, act_col]
                        )
                        * 100
                    ).round(2)
                    print(f'Обновлено реальных цен для горизонта {label}: {mask.sum()}')
    else:
        journal = pd.DataFrame()

    new_entries = pd.DataFrame({
        'forecast_time': now_str,
        'item_id': latest_df['item_id'],
        'name': latest_df['name'],
        'is_clean_signal': latest_df['is_clean_signal'],
        'sell_offers': latest_df['sell_offers'],
        'buy_orders': latest_df['buy_orders'],
        'sell_now': latest_df['sell_price'],
        'real_sell_base': latest_df['real_sell_base'],
        'sell_drop_pct': sell_drop_display,
        'buy_now': latest_df['buy_price'],
        'real_buy_base': latest_df['real_buy_base'],
        'buy_spike_pct': buy_spike_display,
        'min_craft_cost': latest_df['min_craft_cost'],
        'craft_profit_now': craft_profit_now,
        'target_6h': t_6h_str,
        'pred_sell_6h': latest_df['pred_sell_6h'],
        'pred_buy_6h': latest_df['pred_buy_6h'],
        'profit_6h': latest_df['profit_6h'],
        'target_3d': t_3d_str,
        'pred_sell_3d': latest_df['pred_sell_3d'],
        'pred_buy_3d': latest_df['pred_buy_3d'],
        'profit_3d': latest_df['profit_3d'],
        'target_7d': t_7d_str,
        'pred_sell_7d': latest_df['pred_sell_7d'],
        'pred_buy_7d': latest_df['pred_buy_7d'],
        'profit_7d': latest_df['profit_7d'],
        'actual_sell_6h': None,
        'err_sell_6h_pct': None,
        'actual_sell_3d': None,
        'err_sell_3d_pct': None,
        'actual_sell_7d': None,
        'err_sell_7d_pct': None,
    })

    hour_prefix = now_msk.strftime('%Y-%m-%d %H:')
    if not journal.empty:
        journal = journal[
            ~journal['forecast_time'].astype(str).str.startswith(hour_prefix)
        ]

    journal = pd.concat([journal, new_entries], ignore_index=True)
    journal.to_csv(
        JOURNAL_PATH, index=False, sep=';', decimal=',', encoding='utf-8-sig'
    )

    with pd.ExcelWriter(XLSX_PATH, engine='openpyxl') as writer:
        journal.to_excel(writer, index=False, sheet_name='Прогнозы_v6')
        ws = writer.sheets['Прогнозы_v6']
        ws.freeze_panes = 'E2'
        ws.auto_filter.ref = ws.dimensions

        for col in ws.columns:
            max_len = max(
                (len(str(cell.value)) for cell in col if cell.value is not None),
                default=10,
            )
            ws.column_dimensions[col[0].column_letter].width = max_len + 4

    print(f'\nГотово! Прогнозы v6 ({now_str} МСК) сохранены в {DATA_OUT_DIR}.')
    clean_top = (
        new_entries[new_entries['is_clean_signal'] == 1]
        .sort_values('profit_3d', ascending=False)
        .head(5)
    )
    print('\nТоп-5 ЧИСТЫХ сигналов (ликвидность >= 10/6, без пампа) на 3 дня:')
    print(
        clean_top[[
            'name',
            'sell_offers',
            'buy_orders',
            'real_buy_base',
            'min_craft_cost',
            'pred_sell_3d',
            'profit_3d',
        ]].to_string(index=False)
    )


if __name__ == '__main__':
    run_live_cycle()
