# Insuring Four Clubs: Would We Make Money?

What would it look like if **we were the insurer** writing an injury wage policy for Real Madrid, Borussia Dortmund, AS Roma and SS Lazio, priced with this project's model? These results come from [`runs/club_profitability.py`](runs/club_profitability.py) run with its default settings.

```bash
python -m runs.club_profitability          # about a minute; needs the database and runs/player_wages.csv
```

## The policy

- **What it covers:** every squad player's wage for each day of an injury **beyond a 60-day deductible**, plus **2 years of wages** if an injury ends his career.
- **How it is priced:** premium = **1.30 × expected payout**, a 30% loading on the payout the frequency, severity and career-ending models expect for that season's squad.
- **Wages:** each player's own wage from SalarySport (2016/17 on). Listed wages cover 89–95% of each club's insured payroll, and the rest is estimated from market value. All squad payroll matched the model data.
- **Units:** results are a **% of the insured squad's wage bill** per season, and EUR millions.

## Headline results

| | |
|---|---|
| Average premium | **5.3%** of payroll per season |
| Average payout (history) | **2.2%** of payroll |
| Loss ratio (history) | **0.40**: we paid out 40 cents per euro of premium |
| Losing seasons (history) | **3 of 28** club-seasons |
| Total profit, 2016/17–2022/23 | **€136.5m** across the four clubs |
| Chance of a losing season (simulated) | about **1 in 4** for every club |
| Average of the worst 5% of seasons (simulated) | a loss of **12–13%** of payroll, more than twice the premium |

Looking back, the book would have been very profitable. Simulation shows it is riskier than that history suggests. A losing season comes about once every four years, and a bad one costs more than two years of profit.

## 1. History: priced by the model vs what would actually have been paid

Seasons 2016/17–2022/23 (seasons with known career outcomes), % of payroll per season.

| Club | Seasons | Premium % | Payout % | Profit % | Loss ratio | Losing seasons | Worst season % | Total profit (€m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AS Roma | 7 | 4.88 | 3.21 | 1.67 | 0.66 | 1/7 | −2.77 | 12.4 |
| Borussia Dortmund | 7 | 5.87 | 3.61 | 2.26 | 0.62 | 2/7 | −3.68 | 20.0 |
| Real Madrid | 7 | 5.48 | 0.75 | 4.72 | 0.14 | 0/7 | +3.37 | 89.4 |
| SS Lazio | 7 | 5.07 | 1.03 | 4.04 | 0.20 | 0/7 | +2.54 | 14.8 |
| **All four** | **28** | **5.32** | **2.15** | **3.17** | **0.40** | **3/28** | **−3.68** | **136.5** |

Most of the profit comes from Real Madrid: it has the largest payroll (€218–335m) and very few long injuries were paid out, with a loss ratio of 0.14. Roma and Dortmund are where the policy actually gets used. The three losing seasons were Dortmund 2016/17 (−€2.8m), Dortmund 2019/20 (−€0.8m) and Roma 2022/23 (−€2.8m).

<details>
<summary>Season by season (EUR m)</summary>

| Club | Season | Payroll | Premium | Payout | Profit |
|---|---|---:|---:|---:|---:|
| AS Roma | 2016/17 | 95.0 | 4.33 | 2.29 | 2.03 |
| AS Roma | 2017/18 | 91.5 | 4.08 | 1.56 | 2.52 |
| AS Roma | 2018/19 | 102.8 | 4.72 | 0.47 | 4.25 |
| AS Roma | 2019/20 | 126.7 | 6.19 | 3.79 | 2.39 |
| AS Roma | 2020/21 | 123.9 | 6.19 | 3.64 | 2.54 |
| AS Roma | 2021/22 | 99.5 | 4.87 | 3.41 | 1.46 |
| AS Roma | 2022/23 | 102.6 | 5.91 | 8.75 | **−2.84** |
| Borussia Dortmund | 2016/17 | 76.1 | 3.96 | 6.76 | **−2.80** |
| Borussia Dortmund | 2017/18 | 119.3 | 6.35 | 1.86 | 4.49 |
| Borussia Dortmund | 2018/19 | 104.8 | 5.63 | 0.14 | 5.48 |
| Borussia Dortmund | 2019/20 | 143.8 | 8.31 | 9.12 | **−0.81** |
| Borussia Dortmund | 2020/21 | 132.9 | 8.08 | 4.24 | 3.84 |
| Borussia Dortmund | 2021/22 | 118.6 | 7.54 | 2.19 | 5.35 |
| Borussia Dortmund | 2022/23 | 122.1 | 8.49 | 4.05 | 4.44 |
| Real Madrid | 2016/17 | 218.4 | 11.40 | 2.13 | 9.28 |
| Real Madrid | 2017/18 | 231.3 | 12.36 | 0.22 | 12.14 |
| Real Madrid | 2018/19 | 248.8 | 13.38 | 0.15 | 13.23 |
| Real Madrid | 2019/20 | 334.9 | 18.24 | 6.97 | 11.27 |
| Real Madrid | 2020/21 | 320.3 | 16.12 | 4.53 | 11.59 |
| Real Madrid | 2021/22 | 302.2 | 17.51 | 1.97 | 15.54 |
| Real Madrid | 2022/23 | 266.2 | 16.33 | 0.00 | 16.33 |
| SS Lazio | 2016/17 | 38.9 | 1.66 | 0.56 | 1.10 |
| SS Lazio | 2017/18 | 49.5 | 2.39 | 0.62 | 1.77 |
| SS Lazio | 2018/19 | 53.5 | 2.68 | 1.32 | 1.36 |
| SS Lazio | 2019/20 | 46.8 | 2.33 | 0.82 | 1.51 |
| SS Lazio | 2020/21 | 72.0 | 3.62 | 0.23 | 3.39 |
| SS Lazio | 2021/22 | 52.8 | 2.97 | 0.00 | 2.97 |
| SS Lazio | 2022/23 | 47.3 | 2.72 | 0.00 | 2.72 |

</details>

## 2. Simulation: how risky is each season?

5,000 simulated seasons for each club-season (same squads, injuries drawn from the models). Our result is in % of payroll.

| Club | Mean profit % | P(losing season) | Worst 5% avg % | 1-in-100 season % | P(loss) 2024/25 |
|---|---:|---:|---:|---:|---:|
| Real Madrid | 1.27 | 25.1% | −12.7 | −15.9 | 24.5% |
| Borussia Dortmund | 1.36 | 24.7% | −12.3 | −15.7 | 23.7% |
| AS Roma | 1.15 | 24.3% | −11.6 | −14.4 | 23.7% |
| SS Lazio | 1.19 | 24.1% | −13.5 | −16.6 | 24.4% |

- The simulated mean profit (about 1.2% of payroll, which is the 30% loading) is well below the 3.2% earned in history. The real seasons were kinder than the model expects.
- The risk is in the tail. Most seasons are small wins, but a few long injuries or one career ending in a highly paid squad produce losses of 12–16% of payroll. One club alone is not a diversified book, so writing all four together, or reinsuring the tail, matters.

## 3. Sensitivity

### 3a. Historical profit by deductible and loading

All four clubs, % of payroll per season.

| Deductible | 0% | 10% | 20% | **30%** | 50% |
|---|---:|---:|---:|---:|---:|
| 0-day | 0.85 | 2.43 | 4.00 | 5.57 | 8.72 |
| 28-day | 2.49 | 3.19 | 3.88 | 4.57 | 5.96 |
| **60-day** | 1.94 | 2.35 | 2.76 | **3.17** | 3.99 |
| 90-day | 1.49 | 1.78 | 2.07 | 2.36 | 2.93 |
| 180-day | 0.86 | 0.99 | 1.13 | 1.26 | 1.53 |

Every combination made money in history, even with no loading at all.

### 3b. Break-even loading

The loading at which history would have broken even (realized ÷ expected payout − 1). A negative number means history paid out less than the model expected, so even a premium below the expected payout would have been profitable.

| Club | 0-day | 28-day | 60-day | 90-day | 180-day |
|---|---:|---:|---:|---:|---:|
| AS Roma | 2% | −18% | −14% | −15% | −54% |
| Borussia Dortmund | 1% | −13% | −20% | −23% | −20% |
| Real Madrid | 0% | −55% | −82% | −90% | −95% |
| SS Lazio | −25% | −60% | −74% | −78% | −84% |
| **All four** | **−5%** | **−36%** | **−47%** | **−52%** | **−64%** |

With no deductible the model is about right: 1.05× too high in total. The longer the deductible, the more it overestimates what these clubs would have claimed, and the gap is largest for Madrid and Lazio. For long absences the model is conservative for these squads.

### 3c. What if we charged what the clubs actually paid?

[`runs/club_financials.csv`](runs/club_financials.csv) has the real total insurance premium for Dortmund and Real Madrid (none for Roma or Lazio).

| Club | Seasons | Actual premium % | Model premium % | Payout % | Profit % | Total profit (€m) |
|---|---:|---:|---:|---:|---:|---:|
| Borussia Dortmund | 7 | 0.66 | 5.87 | 3.61 | −2.95 | −23.2 |
| Real Madrid | 7 | 1.58 | 5.48 | 0.75 | 0.83 | 14.4 |

The clubs' real premiums are 3–9 times lower than our price for this policy. At Dortmund's real premium we would have lost €23m over seven seasons. Their actual cover must be narrower than this policy: a longer deductible, fewer insured players, or capped benefits.

## Caveats

- **In-sample.** The pricing models are fit on all the data, including these clubs' seasons, so the history test flatters the model. The held-out back-test is in [`runs/pricing_model.ipynb`](runs/pricing_model.ipynb).
- **Seven seasons per club.** SalarySport wages start in 2016/17, and career outcomes are only known through 2022/23. A few seasons with no long injuries can swing the profit a lot.
- **Wages are partly estimated.** 5–11% of each payroll is estimated from market value.
- **Simulated premium.** In section 2 the premium is 1.30 × the *simulated* mean payout, so the mean profit is the loading by construction. The useful numbers there are the chance of a loss and the tail.

## Try other terms

```bash
python -m runs.club_profitability --deductible 90 --loading 0.2
python -m runs.club_profitability --years-left 3            # 3 years of wages for a career ending
python -m runs.club_profitability --wages market            # older market-value wage shares
python -m runs.club_profitability --out profit.csv          # save the club-season table
```
