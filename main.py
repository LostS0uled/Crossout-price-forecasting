from datetime import datetime, timedelta, timezone
import json
import os
import re
import joblib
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
MODEL_PATH = os.path.join(BASE_DIR, 'crossout_model_multi_v5.joblib')
JOURNAL_PATH = os.path.join(BASE_DIR, 'predictions_journal.csv')

def run_live_cycle():
  print('1. Загружаем мультигоризонтные модели v5 (6ч, 3д, 7д)...')
  bundle = joblib.load(MODEL_PATH)
  models = bundle['models']
  features = bundle['features']

  print('2. Получаем актуальный список предметов...')
  html = requests.get(
      URL, headers={'user-agent': HEADERS['user-agent']}
  ).text
  items_raw = re.findall(
      r'\\"id\\":(\d+),\\"name\\":\\"([^"\\]+)\\",\\"rarityId\\":(\d+),\\"factionId\\":(?:\d+|null),\\"categoryId\\":(\d+),\\"typeId\\":(\d+|null),.*?,\\"craftable\\":(\d+)',
      html,
  )

  target_items = {}
  for item_id, name, rarity, category, type_id, craftable in items_raw:
    r_id, c_id = int(rarity), int(category)
    t_id = int(type_id) if type_id != 'null' else -1
    if r_id >= 4 and (c_id in {1, 2, 3} or (c_id == 4 and t_id == 3)):
      target_items[int(item_id)] = {
          'name': name,
          'rarity_id': r_id,
          'category_id': c_id,
          'craftable': int(craftable),
      }

  all_ids = list(target_items.keys())

  print('3. Скачиваем последние 8 дней с шагом 6ч...')
  rows = []
  batch_size = 25
  for i in range(0, len(all_ids), batch_size):
    batch_ids = all_ids[i : i + batch_size]
    payload = json.dumps(
        [{'itemIds': batch_ids, 'days': 8, 'aggregationMinutes': 360}]
    )
    resp = requests.post(URL, headers=HEADERS, data=payload)

    for line in resp.text.splitlines():
      if line.startswith('1:'):
        data_dict = json.loads(line[2:])
        for str_id, history in data_dict.items():
          item_id = int(str_id)
          meta = target_items.get(item_id)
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
  )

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

  # Фильтр перебивов спроса (Buy)
  df['real_buy_base'] = (
      g['buy_price'].transform(lambda x: x.rolling(4, min_periods=1).median()).round(2)
  )
  df['buy_spike_pct'] = (
      (df['buy_price'] - df['real_buy_base']) / df['real_buy_base'] * 100
  ).round(2)

  # Симметричный фильтр демпинга продавцов (Sell)
  df['real_sell_base'] = (
      g['sell_price'].transform(lambda x: x.rolling(4, min_periods=1).median()).round(2)
  )
  df['sell_drop_pct'] = (
      (df['sell_price'] - df['real_sell_base']) / df['real_sell_base'] * 100
  ).round(2)

  latest_df = (
      df.groupby('item_id')
      .tail(1)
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
    p_sell = models[label]['sell'].predict(latest_df[features])
    p_buy = models[label]['buy'].predict(latest_df[features])
    latest_df[f'pred_sell_{label}'] = (
        latest_df['sell_price'] * (1 + p_sell)
    ).round(2)
    latest_df[f'pred_buy_{label}'] = (
        latest_df['buy_price'] * (1 + p_buy)
    ).round(2)
    latest_df[f'profit_{label}'] = (
        latest_df[f'pred_sell_{label}'] * 0.9 - latest_df['real_buy_base']
    ).round(2)

  # Фильтр чистых сигналов для торговли: ликвидность >= 10/6, без пампа спроса (<= 5%), плюс по прибыли на 3д
  latest_df['is_clean_signal'] = (
      (latest_df['sell_offers'] >= 10)
      & (latest_df['buy_orders'] >= 6)
      & (latest_df['buy_spike_pct'].abs() <= 5.0)
      & (latest_df['profit_3d'] > 0)
  ).astype(int)

  current_sell_map = dict(zip(latest_df['item_id'], latest_df['sell_price']))

  # 4. Сверяем старые прогнозы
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
      'sell_drop_pct': latest_df['sell_drop_pct'],
      'buy_now': latest_df['buy_price'],
      'real_buy_base': latest_df['real_buy_base'],
      'buy_spike_pct': latest_df['buy_spike_pct'],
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

  xlsx_path = os.path.join(BASE_DIR, 'predictions_journal.xlsx')
  with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
    journal.to_excel(writer, index=False, sheet_name='Прогнозы_v5')
    ws = writer.sheets['Прогнозы_v5']
    ws.freeze_panes = 'E2'  # закрепляем шапку + время, ID, название и флаг is_clean_signal
    ws.auto_filter.ref = ws.dimensions

    for col in ws.columns:
      max_len = max(
          (len(str(cell.value)) for cell in col if cell.value is not None),
          default=10,
      )
      ws.column_dimensions[col[0].column_letter].width = max_len + 4

  print(f'\nГотово! Прогнозы v5 ({now_str} МСК) сохранены.')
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
          'pred_sell_3d',
          'profit_3d',
      ]].to_string(index=False)
  )

if __name__ == '__main__':
  run_live_cycle()
