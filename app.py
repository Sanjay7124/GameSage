"""GameSage - game purchase assistant. Run: python app.py  ->  http://127.0.0.1:5000"""
import math, random, sqlite3, time, threading, webbrowser
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
import requests, pandas as pd
from flask import Flask, jsonify, render_template
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

app = Flask(__name__)
DB, TTL, HDR = "gamesage.db", 300, {"User-Agent": "GameSage-student-project"}
_cache = {"t": 0, "data": None}; _lock = threading.Lock()

def clean(o):
    if isinstance(o, float) and (o != o or o in (float('inf'), float('-inf'))): return None
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list): return [clean(v) for v in o]
    return o

def get(url, **kw):
    r = requests.get(url, timeout=6, headers=HDR, **kw); r.raise_for_status(); return r.json()

# ---------------- five live sources ----------------
def src_cheapshark():
    deals = get("https://www.cheapshark.com/api/1.0/deals", params={"storeID": 1, "pageSize": 30, "onSale": 1, "sortBy": "Deal Rating"})
    ids = ",".join(d["gameID"] for d in deals)
    low = {}
    try:
        for gid, v in get("https://www.cheapshark.com/api/1.0/games", params={"ids": ids}).items():
            low[gid] = float(v["cheapestPriceEver"]["price"])
    except Exception: pass
    out = []
    for d in deals:
        out.append(dict(game_id=d["gameID"], title=d["title"], sale=float(d["salePrice"]), normal=float(d["normalPrice"]),
            savings=float(d["savings"]), rating=float(d["steamRatingPercent"] or 0), votes=int(d["steamRatingCount"] or 0),
            meta=float(d["metacriticScore"] or 0), deal_rating=float(d["dealRating"] or 0), app_id=d.get("steamAppID"),
            thumb=d.get("thumb"), lowest=low.get(d["gameID"])))
    return out

def src_gamerpower():
    return [dict(title=g["title"], worth=g["worth"], image=g["thumbnail"], url=g["open_giveaway_url"], end=g["end_date"],
                 platforms=g["platforms"], kind=g["type"]) for g in get("https://www.gamerpower.com/api/giveaways", params={"type": "game"})[:24]]

def safe_json(url, **kw):
    for attempt in range(2):
        r = requests.get(url, timeout=6, headers=HDR, **kw)
        if r.status_code == 200 and r.text.strip():
            try: return r.json()
            except ValueError: pass
        time.sleep(0.6)
    raise RuntimeError(f"empty/invalid reply (HTTP {r.status_code}) from {url.split('?')[0]}")

def src_steam(app_id):
    players = pos = neg = None; err = ""
    try: players = safe_json("https://api.steampowered.com/ISteamUserStats/GetNumberOfCurrentPlayers/v1/", params={"appid": app_id})["response"].get("player_count", 0)
    except Exception as e: err = str(e)
    try:
        q = safe_json(f"https://store.steampowered.com/appreviews/{app_id}", params={"json": 1, "num_per_page": 1, "language": "all", "purchase_type": "all"})["query_summary"]
        pos, neg = q.get("total_positive", 0), q.get("total_negative", 0)
    except Exception as e: err = err or str(e)
    if players is None and pos is None: raise RuntimeError(err)
    return (players or 0), (pos or 0), (neg or 0)

def src_freetogame():
    return [dict(title=g["title"], genre=g["genre"], platform=g["platform"], image=g["thumbnail"], url=g["game_url"], desc=g["short_description"])
            for g in get("https://www.freetogame.com/api/games", params={"sort-by": "popularity"})[:24]]

def src_fx():
    try: return float(get("https://api.frankfurter.app/latest", params={"from": "USD", "to": "INR"})["rates"]["INR"])
    except Exception: return float(get("https://api.frankfurter.dev/v1/latest", params={"base": "USD", "symbols": "INR"})["rates"]["INR"])

# ---------------- offline demo fallback (clearly flagged in UI) ----------------
def demo():
    rnd = random.Random(7)
    names = ["Cyber Drifter", "Dungeon Forge", "Star Harvest", "Neon Racer", "Iron Frontier", "Lost Kingdoms", "Pixel Tactics", "Shadow Heist",
             "Ocean Born", "Tower Siege", "Rogue Alchemist", "Sky Pirates", "Frost Legion", "Mech Arena", "Farm Valley 2", "Dark Citadel",
             "Zero Gravity", "Mystic Rails", "Last Outpost", "Pocket Empire", "Hunter's Moon", "Chrono Break", "Velvet Blade", "Rush Hour Heroes"]
    deals = []
    for i, n in enumerate(names * 2):
        normal = rnd.choice([19.99, 29.99, 39.99, 49.99, 59.99]); sv = rnd.choice([10, 25, 40, 50, 60, 75, 85])
        sale = round(normal * (1 - sv / 100), 2); low = round(normal * rnd.choice([.15, .25, .4, .5]), 2)
        deals.append(dict(game_id=str(i), title=n if i < len(names) else n + " Deluxe", sale=sale, normal=normal, savings=float(sv),
            rating=rnd.randint(55, 98), votes=rnd.randint(200, 90000), meta=rnd.choice([0, 65, 72, 80, 88, 92]), deal_rating=round(rnd.uniform(3, 10), 1),
            app_id=str(1000 + i), thumb=None, lowest=low if i < 25 else None))
    gp = [dict(title=f"{g} (Free)", worth=f"${rnd.choice([9.99, 14.99, 19.99])}", image=None, url="#", end="N/A", platforms="PC", kind="Game") for g in names[:8]]
    ftp = [dict(title=g, genre=rnd.choice(["Shooter", "MOBA", "Strategy", "MMORPG", "Card"]), platform="PC", image=None, url="#", desc="Free-to-play demo entry.") for g in names[8:20]]
    return deals, gp, ftp, 83.5

# ---------------- model ----------------
FEATS = ["savings", "deal_rating", "rating", "log_votes", "meta", "ratio", "log_players"]
def model_and_advice(deals):
    df = pd.DataFrame(deals)
    df["log_votes"] = df.votes.map(lambda v: math.log1p(v)); df["log_players"] = df.players.map(lambda v: math.log1p(v))
    df["ratio"] = df.sale / df.normal.where(df.normal > 0, 1)
    lab = df[df.lowest.notna()].copy()
    lab["y"] = (lab.sale <= 1.10 * lab.lowest).astype(int)   # 1 = price near all-time low => BUY NOW
    info = {"trained_on": int(len(lab)), "best": None, "scores": {}}
    if len(lab) < 20 or lab.y.nunique() < 2:
        df["buy_prob"] = (df.savings / 100 * 0.6 + df.deal_rating / 10 * 0.4); info["note"] = "Too few labelled games; using rule-based score."
    else:
        Xtr, Xte, ytr, yte = train_test_split(lab[FEATS], lab.y, test_size=0.3, random_state=42, stratify=lab.y if lab.y.value_counts().min() > 1 else None)
        best = None
        for name, m in {"Random Forest": RandomForestClassifier(200, random_state=42), "Gradient Boosting": GradientBoostingClassifier(random_state=42)}.items():
            m.fit(Xtr, ytr); p = m.predict(Xte)
            sc = dict(accuracy=accuracy_score(yte, p), precision=precision_score(yte, p, zero_division=0), recall=recall_score(yte, p, zero_division=0), f1=f1_score(yte, p, zero_division=0))
            info["scores"][name] = {k: round(v, 3) for k, v in sc.items()}
            if not best or sc["f1"] > best[1]: best = (name, sc["f1"], m)
        info["best"] = best[0]; df["buy_prob"] = best[2].predict_proba(df[FEATS])[:, 1] if len(best[2].classes_) > 1 else 0.5
        info["importance"] = {f: round(float(v), 3) for f, v in zip(FEATS, best[2].feature_importances_)}
    df["advice"] = df.buy_prob.map(lambda p: "BUY NOW" if p >= 0.5 else "WAIT")
    return df, info

def save_snapshot(rows):
    with closing(sqlite3.connect(DB)) as c:
        c.execute("create table if not exists snap(ts int, game_id text, title text, sale real, normal real, players int)")
        c.executemany("insert into snap values(?,?,?,?,?,?)", [(int(time.time()), r["game_id"], r["title"], r["sale"], r["normal"], r["players"]) for r in rows])
        c.commit()
        return c.execute("select count(*) from snap").fetchone()[0]

def build():
    status = {}
    def attempt(name, fn, fallback):
        try:
            r = fn(); status[name] = "live"; return r
        except Exception as e:
            status[name] = "failed: " + str(e)[:110]; print(f"[GameSage] {name} failed -> {e}"); return fallback
    dd, dgp, dftp, dfx = demo()
    live_deals = attempt("CheapShark", src_cheapshark, None)
    if live_deals:
        deals = live_deals[:30]
        st = {"ok": 0, "bad": 0}
        def one(d):
            if st["bad"] >= 4 and not st["ok"]: return None   # Steam blocked: stop wasting time
            try: r = src_steam(d["app_id"]) if d["app_id"] else (0, 0, 0); st["ok"] += 1; return r
            except Exception as e: st["bad"] += 1; one.err = str(e); return None
        one.err = ""
        with ThreadPoolExecutor(4) as ex: res = list(ex.map(one, deals))
        got = sum(1 for r in res if r)
        if got:
            status["Steam APIs"] = "live" if got == len(res) else f"partial ({got}/{len(res)} games)"
        else:
            status["Steam APIs"] = "failed: " + one.err[:110]; print("[GameSage] Steam APIs failed ->", one.err)
        for d, r in zip(deals, res): d["players"], d["pos"], d["neg"] = r or (0, 0, 0)
    else:
        deals = dd; status["Steam APIs"] = "demo"
        for k, d in enumerate(deals): d["players"] = random.Random(k).randint(500, 250000); d["pos"] = d["neg"] = 0
    gp = attempt("GamerPower", src_gamerpower, [])
    ftp = attempt("FreeToGame", src_freetogame, [])
    fx = attempt("Frankfurter", src_fx, 84.0)
    live = all(v == "live" for v in status.values())
    nop = not any(d["players"] for d in deals)
    if nop:
        for d in deals: d["players"] = d["votes"]
    df, info = model_and_advice(deals)
    n = save_snapshot(df.to_dict("records"))
    for col in ("buy_prob",): df[col] = df[col].round(3)
    df = df.where(df.notna(), None)
    return dict(pop_label="Steam reviews (player counts unavailable)" if nop else "Players", live=live, status=status, fx=fx, updated=time.strftime("%d %b %Y %H:%M:%S"), snapshots=n, model=info,
                deals=df.sort_values("buy_prob", ascending=False).to_dict("records"),
                popular=df.sort_values("players", ascending=False).head(10)[["title", "players", "sale", "advice"]].to_dict("records"),
                free=dict(giveaways=gp, f2p=ftp))


@app.route("/")
def index(): return render_template("index.html")

@app.route("/api/data")
def data():
    from flask import request
    with _lock:
        if request.args.get("refresh") or time.time() - _cache["t"] > TTL or not _cache["data"]:
            _cache["data"], _cache["t"] = clean(build()), time.time()
        return jsonify(_cache["data"])

if __name__ == "__main__":
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    app.run(host="127.0.0.1", port=5000, debug=False)
