"""抓取日本ロト系列开奖（loto6.jp / loto7.jp / miniloto.jp 同构数据接口）。
用法：python3 japan/scripts/fetch_loto.py [loto6|loto7|miniloto ...]  → japan/data/<game>.csv

接口有两种格式：
  旧格式（2026-11 以前）：{"all": 总数, "data": [{"n1":..,"o1":..,"nbo":..}, ...]}，按 offset 翻页，一次抓全部历史；
  新格式（2026-11 起）：{"total": 总数, "page":.., "last_page":.., "data": [{"main":[..],"bonus":[..],"draw_order":[..]}, ...]}，
  每页 30 条。新格式下从最新一回往回翻页，只补本地 CSV 里还没有的回，并把字段对回原来的列名。"""
import csv, json, sys, time, urllib.request
from pathlib import Path

SITES = {"loto6": "loto6.jp", "loto7": "loto7.jp", "miniloto": "miniloto.jp"}
M = {"loto6": 6, "loto7": 7, "miniloto": 5}
NB = {"loto6": 1, "loto7": 2, "miniloto": 1}
OUT = Path(__file__).resolve().parent.parent / "data"


def get(url, ref):
    hdr = {"User-Agent": "Mozilla/5.0", "X-Requested-With": "XMLHttpRequest", "Referer": ref}
    for i in range(6):
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=60).read())
        except Exception:
            time.sleep(2 * (i + 1))
    raise RuntimeError(url)


def write(game, keys, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{game}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: int(r["id"])))


def convert(game, d, keys):
    """新格式的一回 → 旧 CSV 的一行（没有对应字段的列留空）"""
    m, nb = M[game], NB[game]
    r = {k: "" for k in keys}
    r["id"], r["date"] = str(d["id"]), d.get("date", "")
    for i, x in enumerate(d.get("main", [])[:m], 1):
        r[f"n{i}"] = f"{int(x):02d}"
    for i, x in enumerate(d.get("draw_order", [])[:m], 1):
        r[f"o{i}"] = f"{int(x):02d}"
    bonus = d.get("bonus", [])
    if nb == 1:
        r["nbo"] = f"{int(bonus[0]):02d}" if bonus else ""
    else:
        for i, x in enumerate(bonus[:2], 1):
            r[f"nbo{i}"] = f"{int(x):02d}"
            r[f"obo{i}"] = f"{int(x):02d}"     # 新接口不给 ボーナス 的出球顺序，按公布顺序填
    for k in keys:
        if k in d and not isinstance(d[k], (list, dict)) and k not in ("id", "date"):
            r[k] = d[k]                        # t1..t6、m1..m6、co、sales、setball_id、setball、sum 等同名字段
    if "stage_id" in r and not r["stage_id"]:
        r["stage_id"] = d.get("stage_id", "")
    return r


def fetch(game, step=100):
    host = SITES[game]
    ref = f"https://{host}/databases/resultlist"
    first = get(f"https://{host}/databases/resultlist/data?count={step}&order=id&order_rule=asc&offset=1", ref)
    if "all" in first:                         # 旧格式：抓全部历史
        rows, d, offset = [], first, 1
        while True:
            rows += d["data"]
            if len(rows) >= d["all"] or not d["data"]:
                break
            offset += step
            time.sleep(1)
            d = get(f"https://{host}/databases/resultlist/data?count={step}&order=id&order_rule=asc&offset={offset}", ref)
        keys = [k for k in rows[0] if not k.endswith(("_g6", "_g11")) and k not in ("rownum",)]
        write(game, keys, rows)
        print(f"{game}: {len(rows)} 回 -> {OUT / (game + '.csv')}", flush=True)
        return
    # 新格式：在本地 CSV 基础上增量补齐
    path = OUT / f"{game}.csv"
    with path.open(encoding="utf-8") as f:
        rd = csv.DictReader(f)
        keys, old = rd.fieldnames, list(rd)
    have = {r["id"] for r in old}
    last = max(int(i) for i in have)
    new, page, seen = [], 1, set()
    while True:
        d = get(f"https://{host}/databases/resultlist/data?order=id&order_rule=desc&page={page}", ref)
        items = d.get("data") or []
        ids = [int(x["id"]) for x in items]
        if not items or set(ids) <= seen:      # 没有更多数据，或者翻页参数没生效（同一页重复返回）
            break
        seen |= set(ids)
        new += [convert(game, x, keys) for x in items if str(x["id"]) not in have]
        if min(ids) <= last or page >= d.get("last_page", page):
            break
        page += 1
        time.sleep(1)
    missing = set(range(last + 1, max([last] + [int(r["id"]) for r in new]) + 1)) - {int(r["id"]) for r in new}
    write(game, keys, old + new)
    tail = f"；⚠️ 中间缺第 {sorted(missing)} 回" if missing else ""
    print(f"{game}: {len(old) + len(new)} 回（新增 {len(new)} 回）-> {path}{tail}", flush=True)


if __name__ == "__main__":
    for g in sys.argv[1:] or SITES:
        fetch(g)
