"""
club_profitability.py — how profitable would it be to insure Real Madrid, Borussia Dortmund, AS Roma and SS Lazio
with our pricing model?

    python -m runs.club_profitability                         # 60-day deductible, 30% loading (a few minutes)
    python -m runs.club_profitability --deductible 90 --loading 0.2 --out profit.csv
    python -m runs.club_profitability --wages market                # old market-value wage shares

The policy (same as club_premiums / club_policy_sim): for every squad player, the insurer pays his wage for the days
of each injury beyond the deductible, plus `years_left` years of wages if an injury ends his career.

Wages (--wages):
  salarysport (default)  each player's own wage from SalarySport (runs/player_wages.csv, made by runs/wages.py),
                         2016/17 on. Players the site doesn't list get a wage estimated from market value. The payroll
                         is the insured squad's wage bill, so every club-season has EUR figures.
  market                 wage = share of the payroll in runs/club_financials.csv, proportional to market value on
                         1 July; EUR only for clubs in that file (not Roma or Lazio).
Results are in % of the insured payroll and in EUR.

For each club-season the insurer charges
    premium = (1 + loading) x expected payout          (expected payout from the frequency, severity and career models)
and the study compares it with
  1. HISTORY: what the policy would actually have paid that season (the squad's real injuries and career endings),
     giving profit = premium - realized payout and the loss ratio = realized payout / premium;
  2. SIMULATION: 5,000 simulated seasons of the same squad (as club_policy_sim), giving the chance the insurer loses
     money in a season and its result in the worst 5% of seasons;
  3. SENSITIVITY: profit by deductible and loading, the break-even loading, and — for clubs in club_financials.csv —
     what the insurer would have made charging the premium the club actually paid.

Caveat: the pricing models are the all-data fits (pricing.models()), so these clubs' own seasons were part of fitting.
The history test is in-sample; the held-out back-test is in runs/pricing_model.ipynb.
"""
import argparse

import numpy as np
import pandas as pd

from model import career
from model import frequency as freq
from model import pricing
from runs import backtest
from runs import club_policy_sim as sim
from runs import club_premiums as cp
from runs import wages as W

# club name used in the output -> team name in player_performances.csv (first team only)
TEAMS = {"Real Madrid": "Real Madrid", "Borussia Dortmund": "Borussia Dortmund", "AS Roma": "AS Roma",
         "SS Lazio": "SS Lazio"}
DEDUCTIBLES = [0, 28, 60, 90, 180]
LOADINGS = [0.0, 0.1, 0.2, 0.3, 0.5]
N_SIMS = 5000


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load(teams=TEAMS, wages="salarysport"):
    """Squad player-seasons matched to the frequency data, with payroll share, expected injuries (lam), P(career-
    ending | injury) (c) and expected days beyond each deductible per injury (ex_d{d}). Also the models and fd."""
    fd = freq.build_dataset()
    last = int(fd["season"].max())
    shares = W.wage_shares if wages == "salarysport" else cp.wage_shares
    squad = shares(cp.squads(teams), cp.market_values())
    squad = squad[squad["season"].between(freq.FIRST_SEASON, last)].reset_index(drop=True)
    b = pricing.models()
    rows = cp.squad_rows(squad, fd, b)
    p = cp.squad_inputs(squad, fd, b, deductibles=DEDUCTIBLES)
    return rows, p, b


def payrolls(rows, fin, wages="salarysport"):
    """EUR m payroll the % figures refer to, per club-season: the insured squad's wage bill (salarysport) or the
    club's gross payroll from club_financials.csv (market). Also the premium the club actually paid (EUR m)."""
    if wages == "salarysport":
        pay = rows.groupby(["club", "season"], as_index=False)["wage_eur"].sum()
        pay["payroll"] = pay.pop("wage_eur") / 1e6
    else:
        pay = fin[["club", "season", "payroll"]]
    return pay.merge(fin[["club", "season", "premium"]].rename(columns={"premium": "actual_premium"}),
                     on=["club", "season"], how="left")


def realized(rows, deductibles=DEDUCTIBLES):
    """Per matched squad player-season: total days beyond each deductible over his injuries that season, and whether
    an injury that season ended his career (career_labelled False = too recent to know)."""
    inj = freq.covered_injuries()
    m = rows[["pid", "season"]].merge(inj[["pid", "season", "days_missed"]], on=["pid", "season"], how="left")
    out = rows[["club", "season", "pid", "share"]].copy()
    for d in deductibles:
        over = (m["days_missed"] - d).clip(lower=0).fillna(0)
        out[f"days_d{d}"] = over.groupby([m["pid"], m["season"]]).sum().reindex(
            pd.MultiIndex.from_frame(rows[["pid", "season"]])).to_numpy()
    act = backtest.actuals(rows, career.build_dataset())
    out["career_ending"] = act["career_ending"].to_numpy()
    out["career_labelled"] = act["career_labelled"].to_numpy()
    return out


def club_seasons(p, r, deductibles=DEDUCTIBLES, years_left=2):
    """Expected and realized payout per club-season and deductible, % of payroll (H1 days + H2 career)."""
    w = p["share"] * p["lam"]
    e = p[["club", "season"]].copy()
    a = r[["club", "season", "career_labelled"]].copy()
    for d in deductibles:
        e[f"exp_d{d}"] = (w * (p[f"ex_d{d}"] / 365 + p["c"] * years_left)) * 100
        a[f"real_d{d}"] = r["share"] * (r[f"days_d{d}"] / 365 + r["career_ending"] * years_left) * 100
    e = e.groupby(["club", "season"]).sum()
    a = a.groupby(["club", "season"]).agg({"career_labelled": "all", **{c: "sum" for c in a.columns if c.startswith("real_")}})
    return e.join(a).reset_index()


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------
def simulate(rows, b, club, deductible, loading, years_left=2, n_sims=N_SIMS, seed=0):
    """Insurer result (premium - payout, % of payroll) in n_sims simulated seasons of each of the club's seasons.
    Premium is (1 + loading) x the simulated mean payout for that season's squad. Returns one array per season."""
    rng = np.random.default_rng(seed)
    mu, cprob, w, tier_idx, ratios = sim.cell_arrays(b, backtest.season_inputs(rows))
    out = {}
    for season, g in rows[rows["club"] == club].groupby("season"):
        ix = g.index.to_numpy()
        s, sh, days, ended, _ = sim.simulate_injuries(g["share"].to_numpy(), g["lam"].to_numpy(), b["frequency"].alpha,
                                                       mu[ix], cprob[ix], w, tier_idx, ratios, n_sims, rng)
        pay = np.bincount(s, weights=sh * (np.maximum(days - deductible, 0) / 365 + ended * years_left),
                          minlength=n_sims) * 100
        out[season] = (1 + loading) * pay.mean() - pay
    return out


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def history_table(t, pay, d, loading):
    """Per club: seasons, premium, realized payout, profit and loss ratio, % of payroll and EUR m (summed)."""
    t = t[t["career_labelled"]].merge(pay, on=["club", "season"], how="left")
    t["premium_pct"] = t["actual_premium"] / t["payroll"] * 100
    t["premium"] = (1 + loading) * t[f"exp_d{d}"]
    t["payout"] = t[f"real_d{d}"]
    t["profit"] = t["premium"] - t["payout"]
    for c in ("premium", "payout", "profit"):
        t[c + "_eur"] = t[c] / 100 * t["payroll"]
    g = t.groupby("club")
    out = pd.DataFrame({
        "seasons": g.size(),
        "first-last": g["season"].agg(lambda s: f"{s.min()}/{(s.min() + 1) % 100:02d}-{s.max()}/{(s.max() + 1) % 100:02d}"),
        "premium %": g["premium"].mean(), "payout %": g["payout"].mean(), "profit %": g["profit"].mean(),
        "loss ratio": g["payout"].sum() / g["premium"].sum(),
        "losing seasons": g.apply(lambda x: f"{(x['profit'] < 0).sum()}/{len(x)}", include_groups=False),
        "worst season %": g["profit"].min(),
        "total profit EUR m": g["profit_eur"].sum(min_count=1),
    })
    tot = {"seasons": len(t), "first-last": "", "premium %": t["premium"].mean(), "payout %": t["payout"].mean(),
           "profit %": t["profit"].mean(), "loss ratio": t["payout"].sum() / t["premium"].sum(),
           "losing seasons": f"{(t['profit'] < 0).sum()}/{len(t)}", "worst season %": t["profit"].min(),
           "total profit EUR m": t["profit_eur"].sum(min_count=1)}
    return pd.concat([out, pd.DataFrame(tot, index=["ALL FOUR"])]), t


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    ap.add_argument("--deductible", type=int, default=60, choices=DEDUCTIBLES, help="days before the policy pays")
    ap.add_argument("--loading", type=float, default=0.30, help="premium = (1 + loading) x expected payout")
    ap.add_argument("--years-left", type=int, default=2, help="years of wages paid if a career ends")
    ap.add_argument("--wages", choices=["salarysport", "market"], default="salarysport",
                    help="player wages: SalarySport figures, or payroll shares by market value")
    ap.add_argument("--out", help="write the club-season table to this CSV")
    a = ap.parse_args()
    d, L, y = a.deductible, a.loading, a.years_left
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    rows, p, b = load(wages=a.wages)
    r = realized(rows)
    t = club_seasons(p, r, years_left=y)
    pay = payrolls(rows, cp.load_financials(), a.wages)
    print(f"POLICY: wages beyond a {d}-day deductible + {y} years of wages if a career ends; "
          f"premium = {1 + L:.2f} x expected payout")
    print(f"Squad payroll matched to the model data: "
          + ", ".join(f"{c} {v:.0%}" for c, v in p.groupby("club")["matched_share"].mean().items()))
    if a.wages == "salarysport":
        lw = rows.assign(lw=rows["wage_eur"].where(rows["listed"], 0)).groupby("club")
        print("Wages: SalarySport, 2016/17 on. Share of insured payroll from listed wages (rest estimated from market "
              "value): " + ", ".join(f"{c} {v:.0%}" for c, v in (lw["lw"].sum() / lw["wage_eur"].sum()).items()))

    # 1. History
    h, ht = history_table(t, pay, d, L)
    print("\n1. HISTORY — the policy priced each season with the model, vs what it would actually have paid")
    base = "the insured squad's wage bill" if a.wages == "salarysport" else "club_financials.csv payroll (EUR where known)"
    print(f"   (% of payroll per season, payroll = {base}; seasons with known career outcomes)")
    print(h.round({"premium %": 2, "payout %": 2, "profit %": 2, "loss ratio": 2, "worst season %": 2,
                   "total profit EUR m": 1}).to_string())

    # 2. Simulation
    print(f"\n2. SIMULATION — {N_SIMS:,} simulated seasons per club-season (same squads), insurer result in % of payroll")
    srows = []
    for club in TEAMS:
        res = simulate(rows, b, club, d, L, y)
        if not res:
            continue
        allr = np.concatenate(list(res.values()))
        tail = np.sort(allr)[: int(np.ceil(0.05 * len(allr)))]
        last = max(res)
        srows.append({"club": club, "mean profit %": allr.mean(), "P(losing season)": (allr < 0).mean(),
                      "worst 5% avg %": tail.mean(), "1-in-100 season %": np.quantile(allr, 0.01),
                      f"P(loss) {last}/{(last + 1) % 100:02d}": (res[last] < 0).mean()})
    print(pd.DataFrame(srows).set_index("club").round(3).to_string())

    # 3. Sensitivity
    lab = t[t["career_labelled"]]
    g = lab.groupby("club")
    print("\n3a. Historical profit % of payroll per season, by deductible (rows) and loading (columns), all four clubs")
    sens = pd.DataFrame({f"{l:.0%}": [((1 + l) * lab[f"exp_d{dd}"] - lab[f"real_d{dd}"]).mean() for dd in DEDUCTIBLES]
                         for l in LOADINGS}, index=[f"{dd}-day" for dd in DEDUCTIBLES])
    print(sens.round(2).to_string())

    print("\n3b. Break-even loading (realized / expected payout - 1): the loading at which history breaks even")
    be = pd.DataFrame({f"{dd}-day": g[f"real_d{dd}"].sum() / g[f"exp_d{dd}"].sum() - 1 for dd in DEDUCTIBLES})
    be.loc["ALL FOUR"] = [lab[f"real_d{dd}"].sum() / lab[f"exp_d{dd}"].sum() - 1 for dd in DEDUCTIBLES]
    print((be * 100).round(0).astype("Int64").astype(str).add("%").to_string())

    m = ht.dropna(subset=["premium_pct"])
    if len(m):
        print("\n3c. Charging the premium the club ACTUALLY paid (club_financials.csv) for this policy instead:")
        c = m.assign(profit_actual=m["premium_pct"] - m["payout"]).groupby("club").agg(
            seasons=("season", "size"), actual_premium_pct=("premium_pct", "mean"), model_premium_pct=("premium", "mean"),
            payout_pct=("payout", "mean"), profit_pct=("profit_actual", "mean"))
        c["total profit EUR m"] = (m["actual_premium"] - m["payout"] / 100 * m["payroll"]).groupby(m["club"]).sum()
        print(c.round(2).to_string())
        missing = sorted(set(TEAMS) - set(m["club"]))
        if missing:
            print(f"   (no actual premiums for {', '.join(missing)})")

    if a.out:
        ht.to_csv(a.out, index=False)
        print(f"\nClub-season table written to {a.out}")


if __name__ == "__main__":
    main()
