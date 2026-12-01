"""
wages.py — player wages from SalarySport (salarysport.com) instead of market-value shares.

    python -m runs.wages            # download the squad wage tables into runs/player_wages.csv (~1 minute)

SalarySport publishes every player's weekly and yearly wage for each club and season from 2016/17 on. They are the
site's estimates (gross, in GBP), not club-reported figures, so treat them as good approximations. EUR is converted
at the site's own rate (1 GBP = 1.20 EUR) so the numbers match what it shows in euros.

player_wages.csv has one row per club, season and player as listed on the site. `wage_shares()` matches those names
to the squad's Transfermarkt player ids and returns the same table as club_premiums.wage_shares, plus wage_eur.
Squad players the site does not list (youth call-ups, players who left mid-season) get a wage estimated from their
market value at the club-season's wage-per-value ratio, so the squad still sums to a full payroll.
"""
import html
import os
import re
import subprocess
import time
import unicodedata

import numpy as np
import pandas as pd

from runs import club_premiums as cp

HERE = os.path.dirname(os.path.abspath(__file__))
WAGES = os.path.join(HERE, "player_wages.csv")
BASE = "https://salarysport.com/football"
SLUGS = {"Real Madrid": "la-liga/real-madrid", "Borussia Dortmund": "bundesliga/borussia-dortmund",
         "AS Roma": "serie-a/as-roma", "SS Lazio": "serie-a/s.s.-lazio"}
SEASONS = range(2016, 2026)          # 2016/17 .. 2025/26
GBP_EUR = 1.20                       # SalarySport's own conversion rate
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
ROW = re.compile(r'<tr data-row data-name="([^"]*)" data-age="([^"]*)" data-weekly="(\d+)" data-yearly="(\d+)"')


# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------
def fetch(slugs=SLUGS, seasons=SEASONS, pause=1.0):
    """Scrape each club-season squad table. Returns club, season, name, age, weekly_gbp, yearly_gbp, wage_eur."""
    out = []
    for club, slug in slugs.items():
        for s in seasons:
            url = f"{BASE}/{slug}/{s}-{(s + 1) % 100:02d}/"
            page = subprocess.run(["curl", "-sSfL", "--max-time", "30", "-A", UA, url], check=True,
                                  capture_output=True, text=True).stdout
            rows = ROW.findall(page)
            print(f"{club} {s}/{(s + 1) % 100:02d}: {len(rows)} players")
            out += [{"club": club, "season": s, "name": html.unescape(n), "age": pd.to_numeric(a, errors="coerce"),
                     "weekly_gbp": int(w), "yearly_gbp": int(y)} for n, a, w, y in rows]
            time.sleep(pause)
    d = pd.DataFrame(out)
    d["wage_eur"] = d["yearly_gbp"] * GBP_EUR
    return d


# --------------------------------------------------------------------------
# Matching to the squad data
# --------------------------------------------------------------------------
def _norm(name):
    """'Vinícius Júnior (2)' -> 'vinicius junior'."""
    s = re.sub(r"\s*\(\d+\)$", "", str(name))
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", " ", re.sub(r"['.]", "", s)).split()


def _names():
    p = pd.read_csv(cp._csv("player_profiles"), usecols=["player_id", "player_name", "name_in_home_country"],
                    low_memory=False)
    return pd.DataFrame({"pid": p["player_id"].astype(str), "name": p["player_name"],
                         "home": p["name_in_home_country"]})


def match(squad, wages, names=None):
    """Attach the site's wage (EUR) to each squad player-season by name, within the same club and season: exact
    full name, then all of the site's name words inside the Transfermarkt name (or name in home country), then the
    same last name. A site name is used once per club-season. Returns squad with wage_eur (NaN = not listed)."""
    names = _names() if names is None else names
    s = squad.merge(names, on="pid", how="left")
    s["tm"] = s["name"].map(_norm)
    s["tm_home"] = s["home"].map(lambda x: _norm(x) if isinstance(x, str) else [])
    s["wage_eur"] = np.nan
    for (club, season), g in s.groupby(["club", "season"]):
        site = wages[(wages["club"] == club) & (wages["season"] == season)]
        left = {i: _norm(n) for i, n in zip(site.index, site["name"])}
        tests = [lambda a, b, h: a == b,
                 lambda a, b, h: set(a) <= set(b) or (h and set(a) <= set(h)),
                 lambda a, b, h: a[-1:] == b[-1:]]
        todo = list(g.index)
        for test in tests:
            for i in list(todo):
                hits = [j for j, a in left.items() if a and test(a, s.at[i, "tm"], s.at[i, "tm_home"])]
                if len(hits) == 1:
                    s.at[i, "wage_eur"] = site.at[hits[0], "wage_eur"]
                    del left[hits[0]]
                    todo.remove(i)
    return s.drop(columns=["name", "home", "tm", "tm_home"])


def load(path=WAGES):
    """player_wages.csv, one row per club, season and name (the site occasionally lists a player twice; the first,
    higher-paid row is kept)."""
    return pd.read_csv(path).drop_duplicates(["club", "season", "name"]).reset_index(drop=True)


def wage_shares(squad, mv, wages=None):
    """Like club_premiums.wage_shares, but each player's share is his SalarySport wage over the squad's total.
    Unlisted players get market value x (listed wages / listed market value) for that club-season. Only
    club-seasons the site covers are kept. Adds wage_eur and listed (True = wage from the site)."""
    wages = load() if wages is None else wages
    s = cp.wage_shares(squad, mv)                                   # gives each player's 1 July market value
    s = s[s.set_index(["club", "season"]).index.isin(wages.set_index(["club", "season"]).index.unique())]
    s = match(s, wages)
    key = ["club", "season"]
    s["listed"] = s["wage_eur"].notna()
    lv = s["value"].where(s["listed"])
    ratio = s["wage_eur"].groupby([s[k] for k in key]).transform("sum") / lv.groupby([s[k] for k in key]).transform("sum")
    s["wage_eur"] = s["wage_eur"].fillna(s["value"] * ratio)
    s["share"] = s["wage_eur"] / s.groupby(key)["wage_eur"].transform("sum")
    return s.reset_index(drop=True)


if __name__ == "__main__":
    w = fetch()
    w.to_csv(WAGES, index=False)
    print(f"{len(w)} player-seasons written to {WAGES}")
