# Cross-check: Energy-Charts vs ENTSO-E (DE-LU)

## Day-ahead price (native resolution, joined on timestamp)
- compared points: 65,667  (only in Energy-Charts: 96, only in ENTSO-E: 0)
- share differing by more than 0.01 EUR/MWh: 0.00%
- max absolute difference: 0.00 EUR/MWh
- mean price: Energy-Charts 109.19, ENTSO-E 109.19

## Monthly mean price, last 14 months (EUR/MWh)
```
         energy_charts  entsoe
ts_utc                        
2025-11          101.9   101.9
2025-12           93.4    93.4
2026-01          110.1   110.1
2026-02           96.5    96.5
2026-03           99.5    99.5
2026-04           78.4    78.4
2026-05           97.6    97.6
2026-06          109.6   109.6
2026-07          105.5   105.5
2026-08          126.9   126.9
2026-09          144.8   144.8
2026-10          169.4   169.4
2026-11          237.1   238.8
2026-12          332.2   332.2
```

## Generation / forecast (hourly means; ratio = Energy-Charts / ENTSO-E)
| series | kind | points | mean ratio | corr | rel. MAE |
|---|---|---|---|---|---|
| solar | actual | 34,502 | 0.963 | 0.9995 | 3.77% |
| solar | forecast | 34,509 | 0.992 | 1.0000 | 0.84% |
| wind_onshore | actual | 34,502 | 0.980 | 0.9996 | 2.17% |
| wind_onshore | forecast | 34,509 | 0.996 | 1.0000 | 0.40% |
| wind_offshore | actual | 34,503 | 0.999 | 1.0000 | 0.15% |
| wind_offshore | forecast | 34,512 | 1.000 | 1.0000 | 0.00% |

Interpretation: a ratio near 1 and correlation near 1 mean the sources agree. Systematic ratio != 1 usually reflects definition differences (e.g. net public vs aggregated generation), not errors.