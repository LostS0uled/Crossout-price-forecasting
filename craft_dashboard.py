import json
import os
import subprocess
import sys

if __name__ == "__main__":
    from streamlit import runtime
    if not runtime.exists():
        from streamlit.web import cli as stcli
        sys.argv = [
            "streamlit",
            "run",
            os.path.abspath(__file__),
            "--server.port",
            "8501",
            "--server.headless",
            "true",
        ]
        if not os.environ.get("STREAMLIT_BROWSER_OPENED"):
            os.environ["STREAMLIT_BROWSER_OPENED"] = "1"
            import webbrowser
            webbrowser.open("http://localhost:8501")
        sys.exit(stcli.main())

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Crossout Craft BOM & Profit Calculator",
    page_icon="⚙️",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "craft_data.json")
SYNC_SCRIPT = os.path.join(BASE_DIR, "sync_craft_data.py")
TEMPLATE_PATH = os.path.join(BASE_DIR, "craft_template.html")

WORKBENCH_FEES = {1: 0.0, 2: 3.0, 3: 3.0, 4: 6.0, 5: 15.0, 6: 75.0, 7: 0.0}

RARITY_NAMES = {
    0: "Ресурс", 1: "Обычная", 2: "Редкая", 3: "Редкая",
    4: "Особая", 5: "Эпическая", 6: "Легендарная", 7: "Реликтовая",
}

RARITY_COLORS = {
    0: "#9aa0a6", 1: "#ffffff", 2: "#4da6ff", 3: "#4da6ff",
    4: "#33d6c5", 5: "#c966ff", 6: "#ffd000", 7: "#ff7700",
}

RARITY_DOTS = {
    0: "⚙️", 1: "⚪", 2: "🔵", 3: "🔵",
    4: "🟢", 5: "🟣", 6: "🟡", 7: "🟠",
}

CATEGORY_NAMES = {
    1: "Кабины",
    2: "Оружие",
    3: "Аппаратура",
    4: "Ходовые",
    5: "Прочее",
}

RESOURCE_IDS = {
    1424, 1425, 1426, 1427, 1428, 1429, 1430, 1431,
    1432, 1433, 1434, 1435, 1436, 1437, 1438, 1439,
    1440, 1441, 1442, 1443,
}

def load_craft_data() -> dict:
    if not os.path.exists(DATA_PATH):
        with st.spinner("База craft_data.json не найдена. Скачиваем рецепты и цены..."):
            subprocess.run([sys.executable, SYNC_SCRIPT], check=True)
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def is_craftable_meta(meta: dict) -> bool:
    return int(meta.get("craftable", 0)) == 1 or int(meta.get("requires_workpiece", 0)) == 1

def solve_optimal_py(item_id: str, items_db: dict, recipes_db: dict, price_mode: str, wb_mode: str, is_root: bool = True) -> float:
    meta = items_db.get(item_id, {})
    buy_unit = float(meta.get("real_buy_base" if price_mode == "buy" else "real_sell_base", 0) or 0)
    recipe = recipes_db.get(item_id)
    if not recipe or not is_craftable_meta(meta) or int(item_id) in RESOURCE_IDS or meta.get("category_id") == 8:
        return buy_unit

    rarity = int(meta.get("rarity_id", 0))
    use_ticket = (wb_mode == "all_free") or (wb_mode == "root_free" and is_root)
    fee = 0.0 if use_ticket else WORKBENCH_FEES.get(rarity, 0.0)
    res_amt = max(1, int(meta.get("result_amount", 1) or 1))

    batch_sum = fee
    for ing in recipe:
        child_unit = solve_optimal_py(str(ing["item_id"]), items_db, recipes_db, price_mode, wb_mode, is_root=False)
        batch_sum += child_unit * float(ing["qty"])

    craft_unit = batch_sum / res_amt
    if is_root or buy_unit <= 0 or craft_unit < buy_unit:
        return craft_unit
    return buy_unit

data_bundle = load_craft_data()
items_db = data_bundle["items"]
recipes_db = data_bundle["recipes"]
updated_at = data_bundle.get("updated_at", "неизвестно")

with st.sidebar:
    st.markdown("### ⚙️ Параметры крафта")
    st.caption(f"Актуальность цен: **{updated_at}**")

    if st.button("🔄 Обновить цены и рецепты", width="stretch"):
        with st.spinner("Синхронизация с crossoutcore.ru (~15 сек)..."):
            subprocess.run([sys.executable, SYNC_SCRIPT], check=True)
        st.rerun()

    st.divider()

    rarity_filter = st.pills(
        "Редкость целевого предмета",
        options=[2, 4, 5, 6, 7],
        default=[4, 5, 6],
        selection_mode="multi",
        format_func=lambda r: RARITY_NAMES[r],
    )

    cat_filter = st.pills(
        "Тип целевого предмета",
        options=[1, 2, 3, 4, 5],
        default=[],
        selection_mode="multi",
        format_func=lambda c: CATEGORY_NAMES[c],
    )

    wp_mode = st.pills(
        "Рецепты с заготовками БП",
        options=["all", "no_wp"],
        default="all",
        selection_mode="single",
        format_func=lambda x: "Показывать все" if x == "all" else "Без заготовок БП",
    )
    hide_workpieces = (wp_mode == "no_wp")

    available_roots = []
    for k in recipes_db.keys():
        if k not in items_db:
            continue
        meta = items_db[k]
        if not is_craftable_meta(meta):
            continue
        if hide_workpieces and int(meta.get("requires_workpiece", 0)) == 1:
            continue
        if rarity_filter and meta["rarity_id"] not in rarity_filter:
            continue
        if cat_filter:
            item_cat = int(meta.get("category_id", 5))
            norm_cat = item_cat if item_cat in {1, 2, 3, 4} else 5
            if norm_cat not in cat_filter:
                continue
        available_roots.append(k)

    available_roots.sort(key=lambda k: (items_db[k]["rarity_id"], items_db[k]["name"]))

    if not available_roots:
        st.warning("По выбранным кнопкам деталей нет — показан весь список.")
        available_roots = sorted(
            [k for k in recipes_db.keys() if k in items_db and is_craftable_meta(items_db[k])],
            key=lambda k: items_db[k]["name"],
        )

    default_idx = 0
    if "screener_selected_id" in st.session_state and st.session_state["screener_selected_id"] in available_roots:
        default_idx = available_roots.index(st.session_state["screener_selected_id"])

    root_id = st.selectbox(
        f"Целевой предмет ({len(available_roots)} шт.)",
        options=available_roots,
        index=default_idx,
        help="Нажмите на список и начните печатать название детали для быстрого поиска",
        format_func=lambda k: f"{RARITY_DOTS.get(items_db[k]['rarity_id'], '⚪')} {items_db[k]['name']}"
        + (" 📜" if items_db[k].get("requires_workpiece") else ""),
    )

    st.divider()

    price_mode = st.pills(
        "База цен закупки ингредиентов",
        options=["buy", "sell"],
        default="buy",
        selection_mode="single",
        format_func=lambda x: "По спросу" if x == "buy" else "По предложению",
    ) or "buy"

    tax_mode = st.pills(
        "Комиссия при продаже",
        options=["tax_on", "tax_off"],
        default="tax_on",
        selection_mode="single",
        format_func=lambda x: "С налогом −10%" if x == "tax_on" else "Без налога (0%)",
    ) or "tax_on"
    apply_tax = (tax_mode == "tax_on")

selected_rarity_id = int(items_db.get(str(root_id), {}).get("rarity_id", 4))
selected_hex = RARITY_COLORS.get(selected_rarity_id, "#CC66AC")

st.markdown(
    f"""
    <style>
    .stApp, [data-testid="stAppViewContainer"] {{
        background: radial-gradient(circle at 20% 0%, #1a1024 0%, #09070c 55%, #07050a 100%) !important;
        color: #f3eaf2 !important;
    }}
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #130e1b 0%, #0b0810 100%) !important;
        border-right: 1px solid rgba(204, 102, 172, 0.25) !important;
    }}
    [data-testid="stHeader"] {{
        background: rgba(9, 7, 12, 0.7) !important;
        backdrop-filter: blur(8px);
    }}
    [data-testid="stSidebar"] button[kind="secondary"],
    [data-testid="stSidebar"] button[kind="pills"] {{
        background-color: #181222 !important;
        border: 1px solid rgba(204, 102, 172, 0.3) !important;
        color: #dfd0dc !important;
        border-radius: 8px !important;
        transition: all 0.15s ease !important;
    }}
    [data-testid="stSidebar"] button[kind="secondary"]:hover,
    [data-testid="stSidebar"] button[kind="pills"]:hover {{
        border-color: #CC66AC !important;
        color: #ffffff !important;
        background-color: #231932 !important;
    }}
    [data-testid="stSidebar"] button[kind="pillsActive"],
    button[kind="pillsActive"] {{
        background: linear-gradient(135deg, #CC66AC 0%, #9b4282 100%) !important;
        border: 1px solid #e68ac8 !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 10px rgba(204, 102, 172, 0.35) !important;
    }}
    .stButton > button {{
        background: linear-gradient(135deg, #CC66AC 0%, #963e7c 100%) !important;
        border: 1px solid #e588c7 !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        border-radius: 9px !important;
        box-shadow: 0 4px 14px rgba(204, 102, 172, 0.28) !important;
    }}
    .stButton > button:hover {{
        filter: brightness(1.1);
        transform: translateY(-1px);
    }}
    /* Фон и рамка для selectbox в сайдбаре */
    [data-testid="stSidebar"] [data-baseweb="select"] > div,
    [data-testid="stSidebar"] [data-baseweb="select"] > div:focus-within,
    [data-testid="stSidebar"] [data-baseweb="select"] > div:hover {{
        background-color: #130e1b !important;
        border-color: {selected_hex} !important;
        box-shadow: 0 0 10px {selected_hex}33 !important;
        border-radius: 9px !important;
    }}
    /* Фон и рамка для selectbox на основном экране (в тон фонy сайта) */
    [data-baseweb="select"] > div,
    [data-baseweb="select"] > div:focus-within,
    [data-baseweb="select"] > div:hover,
    [data-baseweb="select"] div[aria-expanded] {{
        background-color: #130e1b !important;
        border-color: rgba(204, 102, 172, 0.45) !important;
        box-shadow: none !important;
        border-radius: 9px !important;
        color: #f3eaf2 !important;
    }}
    /* Выпадающее меню selectbox */
    [data-baseweb="popover"] > div,
    [data-baseweb="popover"] ul[role="listbox"] {{
        background-color: #130e1b !important;
        border: 1px solid rgba(204, 102, 172, 0.4) !important;
        border-radius: 10px !important;
    }}
    [data-baseweb="popover"] ul[role="listbox"] li:hover,
    [data-baseweb="popover"] ul[role="listbox"] li[aria-selected="true"] {{
        background-color: rgba(204, 102, 172, 0.18) !important;
    }}
    hr {{ border-color: rgba(204, 102, 172, 0.2) !important; }}
    .scr-wrap {{
        background: linear-gradient(180deg, #171122 0%, #0d0a12 100%);
        border: 1px solid rgba(204, 102, 172, 0.35);
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.55);
        margin-bottom: 14px;
    }}
    table.scr-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 13.5px;
        color: #f3eaf2;
    }}
    table.scr-table thead th {{
        background: rgba(204, 102, 172, 0.12);
        color: #c9b5c6;
        font-size: 11.5px;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        font-weight: 700;
        padding: 13px 14px;
        text-align: left;
        border-bottom: 1px solid rgba(204, 102, 172, 0.3);
    }}
    table.scr-table thead th.scr-num {{ text-align: right; }}
    table.scr-table thead th.scr-center {{ text-align: center; }}
    table.scr-table tbody tr {{
        border-bottom: 1px solid rgba(204, 102, 172, 0.12);
        transition: background 0.15s ease;
    }}
    table.scr-table tbody tr:last-child {{ border-bottom: none; }}
    table.scr-table tbody tr:hover {{ background: rgba(204, 102, 172, 0.11); }}
    table.scr-table td {{ padding: 10px 14px; vertical-align: middle; }}
    .scr-rank {{ color: #8c7a89; font-weight: 700; width: 42px; }}
    .scr-item {{ display: flex; align-items: center; gap: 10px; font-weight: 600; color: #ffffff; }}
    .scr-item img {{
        width: 32px; height: 32px; object-fit: contain;
        background: #09070c; border-radius: 7px; padding: 2px;
        border: 1px solid rgba(204, 102, 172, 0.25);
    }}
    .scr-dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; flex-shrink: 0; }}
    .scr-rarity {{
        font-size: 11.5px; font-weight: 600; padding: 3px 9px;
        border-radius: 6px; border: 1px solid; background: rgba(0, 0, 0, 0.25);
    }}
    .scr-center {{ text-align: center; }}
    .scr-badge-wp {{
        font-size: 11px; padding: 3px 8px; border-radius: 6px;
        background: rgba(180, 83, 9, 0.25); border: 1px solid rgba(245, 158, 11, 0.4); color: #fbbf24;
    }}
    .scr-muted {{ color: #6e5d6b; }}
    .scr-num {{ text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }}
    .scr-num small {{ color: #8c7a89; font-weight: 400; }}
    .scr-num.pos {{ color: #4ade80; font-weight: 800; }}
    .scr-num.neg {{ color: #f87171; font-weight: 800; }}
    </style>
    """,
    unsafe_allow_html=True,
)

default_ticket = "paid"

payload = {
    "rootId": str(root_id),
    "priceMode": price_mode,
    "defaultTicket": default_ticket,
    "applyTax": apply_tax,
    "items": items_db,
    "recipes": recipes_db,
    "resourceIds": list(RESOURCE_IDS),
    "fees": {str(k): v for k, v in WORKBENCH_FEES.items()},
    "colors": {str(k): v for k, v in RARITY_COLORS.items()},
}

with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
    html_template = f.read()

html_out = html_template.replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))
components.html(html_out, height=825)

st.divider()
col_head, col_sort = st.columns([3, 1])
with col_head:
    st.subheader("Топ-15 самых выгодных крафтов прямо сейчас")
    st.caption("Автоматический прогон рекурсивного авто-оптимума по всем доступным рецептам с учётом выбранных настроек в сайдбаре")
with col_sort:
    sort_by = st.pills(
        "Сортировать рейтинг",
        options=["profit", "roi"],
        default="profit",
        selection_mode="single",
        format_func=lambda x: "По прибыли (мон.)" if x == "profit" else "По ROI (%)",
    ) or "profit"

screener_rows = []
for k in available_roots:
    meta = items_db[k]
    sell_base = float(meta.get("real_sell_base", 0) or 0)
    if sell_base <= 0:
        continue
    min_cost = solve_optimal_py(k, items_db, recipes_db, price_mode, default_ticket, is_root=True)
    if min_cost <= 0:
        continue
    sell_final = sell_base * 0.9 if apply_tax else sell_base
    profit_val = sell_final - min_cost
    roi_val = (profit_val / min_cost) * 100

    screener_rows.append({
        "id": k,
        "Предмет": meta["name"],
        "Редкость": RARITY_NAMES.get(meta["rarity_id"], "?"),
        "Заготовка": "📜 Да" if meta.get("requires_workpiece") else "—",
        "Мин. себестоимость (мон.)": round(min_cost, 2),
        "Продажа (мон.)": round(sell_final, 2),
        "Прибыль (мон.)": round(profit_val, 2),
        "ROI (%)": round(roi_val, 1),
    })

if screener_rows:
    df_scr = pd.DataFrame(screener_rows)
    sort_col = "Прибыль (мон.)" if sort_by == "profit" else "ROI (%)"
    df_top = df_scr.sort_values(sort_col, ascending=False).head(15).reset_index(drop=True)
    df_top.index = df_top.index + 1

    pick_col1, pick_col2 = st.columns([3, 1])
    with pick_col1:
        chosen_from_top = st.selectbox(
            "Быстро открыть схему крафта из Топ-15:",
            options=df_top["id"].tolist(),
            format_func=lambda cid: f"#{df_top[df_top['id']==cid].index[0]} — {RARITY_DOTS.get(items_db[cid]['rarity_id'], '⚪')} {items_db[cid]['name']} (прибыль: {df_top[df_top['id']==cid]['Прибыль (мон.)'].values[0]:+.2f} мон.)",
        )
    with pick_col2:
        st.write("")
        st.write("")
        if st.button("🎯 Показать на схеме выше", width="stretch"):
            st.session_state["screener_selected_id"] = chosen_from_top
            st.rerun()

    rows_html = []
    for idx, r in df_top.iterrows():
        cid = r["id"]
        meta = items_db[cid]
        r_id = int(meta.get("rarity_id", 1))
        r_hex = RARITY_COLORS.get(r_id, "#ffffff")
        r_name = RARITY_NAMES.get(r_id, "?")
        wp_html = '<span class="scr-badge-wp">📜 Заготовка</span>' if meta.get("requires_workpiece") else '<span class="scr-muted">—</span>'
        prof = r["Прибыль (мон.)"]
        roi = r["ROI (%)"]
        prof_cls = "pos" if prof >= 0 else "neg"
        img_src = "https://crossoutcore.ru" + f"/images/items/{cid}.webp"
        img_alt = "https://crossoutcore.ru" + f"/images/{cid}.webp"

        rows_html.append(
            f'<tr>'
            f'<td class="scr-rank">#{idx}</td>'
            f'<td class="scr-item"><span class="scr-dot" style="background:{r_hex};box-shadow:0 0 8px {r_hex}88;"></span>'
            f'<img src="{img_src}" onerror="if(!this.dataset.t){{this.dataset.t=1;this.src=\'{img_alt}\';}}else{{this.style.display=\'none\';}}" /><span>{meta["name"]}</span></td>'
            f'<td><span class="scr-rarity" style="color:{r_hex};border-color:{r_hex}55;">{r_name}</span></td>'
            f'<td class="scr-center">{wp_html}</td>'
            f'<td class="scr-num">{r["Мин. себестоимость (мон.)"]:.2f} <small>мон.</small></td>'
            f'<td class="scr-num">{r["Продажа (мон.)"]:.2f} <small>мон.</small></td>'
            f'<td class="scr-num {prof_cls}">{prof:+.2f} <small>мон.</small></td>'
            f'<td class="scr-num {prof_cls}">{roi:+.1f}%</td>'
            f'</tr>'
        )

    table_html = (
        '<div class="scr-wrap"><table class="scr-table"><thead><tr>'
        '<th>#</th><th>Предмет</th><th>Редкость</th><th class="scr-center">Заготовка</th>'
        '<th class="scr-num">Мин. себестоимость</th><th class="scr-num">Продажа</th>'
        '<th class="scr-num">Прибыль</th><th class="scr-num">ROI</th>'
        f'</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>'
    )
    st.markdown(table_html, unsafe_allow_html=True)

components.html(
    """
    <script>
    (function() {
      const doc = window.parent.document;

      function smoothScrollTop() {
        const allEls = Array.from(doc.querySelectorAll('*')).filter(el => el.scrollTop > 0);
        if (doc.documentElement.scrollTop > 0) allEls.push(doc.documentElement);
        if (doc.body.scrollTop > 0) allEls.push(doc.body);

        const targets = allEls.length > 0 ? allEls : [
          doc.querySelector('[data-testid="stAppViewContainer"]'),
          doc.querySelector('section.main'),
          doc.documentElement
        ].filter(Boolean);

        const startPositions = targets.map(el => el.scrollTop);
        if (startPositions.every(p => p <= 0)) return;

        const duration = 850;
        let startTime = null;

        function easeInOutSine(t) {
          return 0.5 * (1 - Math.cos(Math.PI * t));
        }

        function step(timestamp) {
          if (!startTime) startTime = timestamp;
          const elapsed = timestamp - startTime;
          const progress = Math.min(1, elapsed / duration);
          const eased = easeInOutSine(progress);

          targets.forEach((el, idx) => {
            el.scrollTop = startPositions[idx] * (1 - eased);
          });

          if (progress < 1) {
            window.parent.requestAnimationFrame(step);
          }
        }

        window.parent.requestAnimationFrame(step);
      }

      if (!window.parent._craftScrollHooked) {
        window.parent._craftScrollHooked = true;
        doc.addEventListener('click', function(e) {
          const btn = e.target.closest('button');
          if (btn && btn.innerText && btn.innerText.includes('Показать на схеме выше')) {
            smoothScrollTop();
          }
        }, true);
      }
    })();
    </script>
    """,
    height=1,
)
