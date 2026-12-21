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
MODEL_PATH = os.path.join(BASE_DIR, 'crossout_model_6h_v3.joblib')
JOURNAL_PATH = os.path.join(BASE_DIR, 'predictions_journal.csv')


def run_live_cycle():
  print('1. Загружаем 6-часовые модели (Sell + Buy)...')
  bundle = joblib.load(MODEL_PATH)
  model_sell = bundle['model_sell']
  model_buy = bundle['model_buy']
  features = bundle['features']
  horizon_hours = bundle.get('horizon_hours', 6)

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

  print('3. Скачиваем последние 8 дней с шагом 6ч (для лагов и фильтра стакана)...')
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

  # Считаем 6-часовые, 24-часовые и недельные лаги, как при обучении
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

  # Фильтр ложных пиков спроса за последние 24 часа (4 замера по 6ч)
  df['real_buy_base'] = (
      g['buy_price'].transform(lambda x: x.rolling(4, min_periods=1).median()).round(2)
  )
  df['buy_spike_pct'] = (
      (df['buy_price'] - df['real_buy_base']) / df['real_buy_base'] * 100
  ).round(2)

  # Берём самую свежую строчку по каждому предмету
  latest_df = (
      df.groupby('item_id')
      .tail(1)
      .dropna(subset=['sell_price_lag28', 'buy_price_lag28'])
      .copy()
  )

  # Время по Москве (UTC+3) для удобного чтения в таблице
  msk_tz = timezone(timedelta(hours=3))
  now_msk = datetime.now(msk_tz)
  target_msk = now_msk + timedelta(hours=horizon_hours)

  now_str = now_msk.strftime('%Y-%m-%d %H:%M')
  target_str = target_msk.strftime('%Y-%m-%d %H:%M')

  # Делаем прогнозы на +6 часов
  pred_sell_pct = model_sell.predict(latest_df[features])
  pred_buy_pct = model_buy.predict(latest_df[features])

  latest_df['pred_sell_next'] = (
      latest_df['sell_price'] * (1 + pred_sell_pct)
  ).round(2)
  latest_df['pred_buy_next'] = (
      latest_df['buy_price'] * (1 + pred_buy_pct)
  ).round(2)

  # Ожидаемая прибыль от очищенной 24-часовой базы спроса
  latest_df['expected_flip_profit'] = (
      latest_df['pred_sell_next'] * 0.9 - latest_df['real_buy_base']
  ).round(2)

  current_sell_map = dict(zip(latest_df['item_id'], latest_df['sell_price']))
  current_buy_map = dict(zip(latest_df['item_id'], latest_df['buy_price']))

  # 4. Сверяем старые прогнозы, срок которых уже наступил
  if os.path.exists(JOURNAL_PATH):
    journal = pd.read_csv(JOURNAL_PATH, sep=';', decimal=',')

    mask = (journal['actual_sell'].isna()) & (
        journal['target_time'] <= now_str
    )
    if mask.any():
      journal.loc[mask, 'actual_sell'] = journal.loc[mask, 'item_id'].map(
          current_sell_map
      )
      journal.loc[mask, 'actual_buy'] = journal.loc[mask, 'item_id'].map(
          current_buy_map
      )

      journal.loc[mask, 'err_sell_pct'] = (
          (
              (journal.loc[mask, 'pred_sell'] - journal.loc[mask, 'actual_sell'])
              .abs()
              / journal.loc[mask, 'actual_sell']
          )
          * 100
      ).round(2)

      journal.loc[mask, 'err_buy_pct'] = (
          (
              (journal.loc[mask, 'pred_buy'] - journal.loc[mask, 'actual_buy'])
              .abs()
              / journal.loc[mask, 'actual_buy']
          )
          * 100
      ).round(2)
      print(f'Обновлено реальных цен за прошлые прогнозы: {mask.sum()}')
  else:
    journal = pd.DataFrame()

  new_entries = pd.DataFrame({
      'forecast_time': now_str,
      'target_time': target_str,
      'item_id': latest_df['item_id'],
      'name': latest_df['name'],
      'sell_now': latest_df['sell_price'],
      'pred_sell': latest_df['pred_sell_next'],
      'buy_now': latest_df['buy_price'],
      'real_buy_base': latest_df['real_buy_base'],
      'buy_spike_pct': latest_df['buy_spike_pct'],
      'pred_buy': latest_df['pred_buy_next'],
      'expected_flip_profit': latest_df['expected_flip_profit'],
      'actual_sell': None,
      'actual_buy': None,
      'err_sell_pct': None,
      'err_buy_pct': None,
  })

  # Защита от дублей в течение одного часа
  hour_prefix = now_msk.strftime('%Y-%m-%d %H:')
  if not journal.empty:
    journal = journal[
        ~journal['forecast_time'].astype(str).str.startswith(hour_prefix)
    ]

  journal = pd.concat([journal, new_entries], ignore_index=True)
  journal.to_csv(
      JOURNAL_PATH, index=False, sep=';', decimal=',', encoding='utf-8-sig'
  )

  # Сохраняем красивый Excel-файл
  xlsx_path = os.path.join(BASE_DIR, 'predictions_journal.xlsx')
  with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
    journal.to_excel(writer, index=False, sheet_name='Прогнозы_6ч')
    ws = writer.sheets['Прогнозы_6ч']

    ws.freeze_panes = 'A2'
    ws.auto_filter.ref = ws.dimensions

    for col in ws.columns:
      max_len = max(
          (len(str(cell.value)) for cell in col if cell.value is not None),
          default=10,
      )
      ws.column_dimensions[col[0].column_letter].width = max_len + 4

  print(
      f'\nГотово! Прогнозы на {target_str} (МСК) сохранены в CSV и'
      ' predictions_journal.xlsx'
  )
  print('\nТоп-5 предметов по ожидаемой чистой прибыли (на следующие 6 часов):')
  top_profit = new_entries.sort_values(
      'expected_flip_profit', ascending=False
  ).head(5)
  print(
      top_profit[[
          'name',
          'buy_now',
          'real_buy_base',
          'buy_spike_pct',
          'pred_sell',
          'expected_flip_profit',
      ]].to_string(index=False)
  )


if __name__ == '__main__':
  run_live_cycle()
