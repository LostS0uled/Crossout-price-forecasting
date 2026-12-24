from datetime import datetime, timedelta, timezone
import json
import os
import re
import numpy as np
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
DATA_PATH = os.path.join(BASE_DIR, 'craft_data.json')

RESOURCE_CONFIG = {
    1424: {'small': 100, 'large': 1000, 'api_div': 100.0},
    1425: {'small': 100, 'large': 1000, 'api_div': 100.0},
    1426: {'small': 10, 'large': 100, 'api_div': 100.0},
    1427: {'small': 10, 'large': 100, 'api_div': 100.0},
    1428: {'small': 100, 'large': 1000, 'api_div': 10.0},
    1429: {'small': 100, 'large': 1000, 'api_div': 10.0},
    1430: {'small': 100, 'large': 1000, 'api_div': 100.0},
    1431: {'small': 100, 'large': 1000, 'api_div': 100.0},
    1432: {'small': 100, 'large': 1000, 'api_div': 100.0},
    1433: {'small': 100, 'large': 1000, 'api_div': 100.0},
    1434: {'small': 100, 'large': 1000, 'api_div': 100.0},
    1435: {'small': 100, 'large': 1000, 'api_div': 100.0},
    1436: {'small': 100, 'large': 1000, 'api_div': 100.0},
    1437: {'small': 100, 'large': 1000, 'api_div': 100.0},
    1438: {'small': 100, 'large': 1000, 'api_div': 100.0},
    1439: {'small': 100, 'large': 1000, 'api_div': 100.0},
    1440: {'small': 100, 'large': 1000, 'api_div': 100.0},
    1441: {'small': 100, 'large': 1000, 'api_div': 100.0},
    1442: {'small': 100, 'large': 1000, 'api_div': 100.0},
    1443: {'small': 100, 'large': 1000, 'api_div': 100.0},
}


def sync_all():
    print('1. Загружаем справочник предметов и рецептов с crossoutcore.ru...')
    html = requests.get(
        URL + '/market/', headers={'user-agent': HEADERS['user-agent']}
    ).text

    # Парсим карточки предметов
    items_raw = re.findall(
        r'\\"id\\":(\d+),\\"name\\":\\"([^"\\]+)\\",\\"rarityId\\":(\d+),\\"factionId\\":(?:\d+|null),\\"categoryId\\":(\d+),\\"typeId\\":(\d+|null),.*?,\\"craftable\\":(\d+)',
        html,
    )

    items_db = {}
    for item_id, name, rarity, category, type_id, craftable in items_raw:
        iid = int(item_id)
        items_db[str(iid)] = {
            'name': name,
            'rarity_id': int(rarity),
            'category_id': int(category),
            'craftable': int(craftable),
            'requires_workpiece': 0,
            'result_amount': 1,
            'real_buy_base': 0.0,
            'real_sell_base': 0.0,
        }

    # Парсим рецепты, выход партии и флаг заготовки
    recipes_db = {}
    recipe_blocks = re.findall(
        r'\\"itemId\\":(\d+),\\"resultAmount\\":(\d+),\\"requiresWorkpiece\\":(true|false|0|1),\\"ingredients\\":\[(.*?)\]',
        html,
    )
    for item_id, res_amt, req_wp, ing_str in recipe_blocks:
        ings = re.findall(
            r'\\"itemId\\":(\d+),\\"amount\\":(\d+)', ing_str
        )
        if ings:
            clean_ings = []
            for ing_id, amt in ings:
                q = int(amt)
                if int(ing_id) in RESOURCE_CONFIG and q in (400, 600):
                    q = 200
                clean_ings.append({'item_id': int(ing_id), 'qty': q})
            recipes_db[str(item_id)] = clean_ings

            if str(item_id) in items_db:
                items_db[str(item_id)]['result_amount'] = max(1, int(res_amt))
                items_db[str(item_id)]['requires_workpiece'] = (
                    1 if str(req_wp) in ('true', '1') else 0
                )

    # Сохраняем существующие рецепты, если в HTML часть подгружается динамически
    if os.path.exists(DATA_PATH):
        with open(DATA_PATH, 'r', encoding='utf-8') as f:
            old_data = json.load(f)
        for k, v in old_data.get('recipes', {}).items():
            if k not in recipes_db:
                recipes_db[k] = v
        for k, m in old_data.get('items', {}).items():
            if k not in items_db:
                items_db[k] = m
            else:
                if m.get('requires_workpiece') and not items_db[k].get('requires_workpiece'):
                    items_db[k]['requires_workpiece'] = m['requires_workpiece']
                if m.get('result_amount', 1) > 1 and items_db[k].get('result_amount', 1) == 1:
                    items_db[k]['result_amount'] = m['result_amount']

    # Применяем конфигурацию лотов ресурсов
    for res_id, cfg in RESOURCE_CONFIG.items():
        s_id = str(res_id)
        if s_id not in items_db:
            items_db[s_id] = {
                'name': f'Ресурс #{res_id}',
                'rarity_id': 0,
                'category_id': 8,
                'craftable': 0,
                'requires_workpiece': 0,
                'result_amount': 1,
            }
        items_db[s_id]['small_size'] = cfg['small']
        items_db[s_id]['large_size'] = cfg['large']

    all_ids = [int(k) for k in items_db.keys()]
    print(f'2. Скачиваем свежие котировки для {len(all_ids)} позиций...')

    batch_size = 30
    for i in range(0, len(all_ids), batch_size):
        batch_ids = all_ids[i : i + batch_size]
        payload = json.dumps(
            [{'itemIds': batch_ids, 'days': 2, 'aggregationMinutes': 360}]
        )
        resp = requests.post(URL, headers=HEADERS, data=payload)

        for line in resp.text.splitlines():
            if line.startswith('1:'):
                data_dict = json.loads(line[2:])
                for str_id, history in data_dict.items():
                    if not history or str_id not in items_db:
                        continue
                    # Берём последний актуальный 6-часовой замер (без 24ч запаздывания)
                    valid_pts = [
                        p for p in history
                        if float(p.get('s', 0)) > 0 and float(p.get('b', 0)) > 0
                    ]
                    if not valid_pts:
                        continue
                    last_pt = valid_pts[-1]
                    raw_buy = float(last_pt['b'])
                    raw_sell = float(last_pt['s'])

                    iid = int(str_id)
                    if iid in RESOURCE_CONFIG:
                        cfg = RESOURCE_CONFIG[iid]
                        div = cfg['api_div']
                        unit_buy = raw_buy / div
                        unit_sell = raw_sell / div

                        items_db[str_id]['real_buy_base'] = round(unit_buy, 6)
                        items_db[str_id]['real_sell_base'] = round(unit_sell, 6)
                        items_db[str_id]['small_buy'] = round(unit_buy * cfg['small'], 2)
                        items_db[str_id]['small_sell'] = round(unit_sell * cfg['small'], 2)
                        items_db[str_id]['large_buy'] = round(unit_buy * cfg['large'], 2)
                        items_db[str_id]['large_sell'] = round(unit_sell * cfg['large'], 2)
                    else:
                        items_db[str_id]['real_buy_base'] = round(raw_buy, 2)
                        items_db[str_id]['real_sell_base'] = round(raw_sell, 2)

    msk_tz = timezone(timedelta(hours=3))
    updated_at = datetime.now(msk_tz).strftime('%Y-%m-%d %H:%M МСК')

    with open(DATA_PATH, 'w', encoding='utf-8') as f:
        json.dump(
            {
                'updated_at': updated_at,
                'items': items_db,
                'recipes': recipes_db,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f'Готово! База craft_data.json обновлена ({updated_at}).')


if __name__ == '__main__':
    sync_all()
