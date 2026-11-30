# Training report (aggregates only)

Last monitor tick of each run; validation children only. NOT a test result.

| arm   | set      |   n |     dS |   break_rate |   veto |   terminated |   max_share |   dominance_flags |
|:------|:---------|----:|-------:|-------------:|-------:|-------------:|------------:|------------------:|
| A     | VAL_s12  |  10 | 0.1774 |       0.111  | 0.0331 |       0.0756 |      0.3624 |                 0 |
| R12   | VAL_s12  |  10 | 0.1876 |       0.1067 | 0.0304 |       0.0526 |      0.4055 |                 0 |
| R12E  | VAL_s12  |  10 | 0.1933 |       0.1087 | 0.0361 |       0.0489 |      0.4055 |                 0 |
| R12E  | VAL_s12E |  10 | 0.1722 |       0.1279 | 0.0388 |       0.0674 |      0.3934 |                 0 |

## H9 (pre-registered): R12 > A on held-out children

| hypothesis                                |   n_runs_per_arm |   mean_A |   mean_R12 |   diff |   ci_lo |   ci_hi |   hedges_g |   p_exact_one_sided |    MDE | supported   |
|:------------------------------------------|-----------------:|---------:|-----------:|-------:|--------:|--------:|-----------:|--------------------:|-------:|:------------|
| H9: R12 > A on held-out children (T2_s12) |               10 |   0.1776 |     0.1877 | 0.0101 | -0.0054 |  0.0253 |     0.5213 |              0.1237 | 0.0217 | False       |

## Cross-evaluation (held-out children)

| arm                        | set                   |   n_runs |   mean |       sd |
|:---------------------------|:----------------------|---------:|-------:|---------:|
| A                          | T2_s12                |       10 | 0.1776 |   0.0226 |
| A                          | T2_s12E               |       10 | 0.1516 |   0.0307 |
| A                          | T2_s12E_fresh         |       10 | 0.1792 |   0.0235 |
| A                          | T2_s12E_moderate_load |       10 | 0.1519 |   0.0334 |
| A                          | T2_s12E_heavy_load    |       10 | 0.1372 |   0.036  |
| R12                        | T2_s12                |       10 | 0.1877 |   0.0133 |
| R12                        | T2_s12E               |       10 | 0.1658 |   0.0165 |
| R12                        | T2_s12E_fresh         |       10 | 0.1919 |   0.0137 |
| R12                        | T2_s12E_moderate_load |       10 | 0.1661 |   0.0185 |
| R12                        | T2_s12E_heavy_load    |       10 | 0.1552 |   0.0228 |
| R12E                       | T2_s12                |       10 | 0.1929 |   0.0151 |
| R12E                       | T2_s12E               |       10 | 0.1764 |   0.0212 |
| R12E                       | T2_s12E_fresh         |       10 | 0.1972 |   0.0172 |
| R12E                       | T2_s12E_moderate_load |       10 | 0.1757 |   0.0226 |
| R12E                       | T2_s12E_heavy_load    |       10 | 0.1679 |   0.0233 |
| baseline:do_nothing        | T2_s12                |        1 | 0.0505 | nan      |
| baseline:do_nothing        | T2_s12E               |        1 | 0.0274 | nan      |
| baseline:do_nothing        | T2_s12E_fresh         |        1 | 0.0502 | nan      |
| baseline:do_nothing        | T2_s12E_moderate_load |        1 | 0.0251 | nan      |
| baseline:do_nothing        | T2_s12E_heavy_load    |        1 | 0.013  | nan      |
| baseline:static_curriculum | T2_s12                |        1 | 0.0473 | nan      |
| baseline:static_curriculum | T2_s12E               |        1 | 0.0262 | nan      |
| baseline:static_curriculum | T2_s12E_fresh         |        1 | 0.047  | nan      |
| baseline:static_curriculum | T2_s12E_moderate_load |        1 | 0.0243 | nan      |
| baseline:static_curriculum | T2_s12E_heavy_load    |        1 | 0.0128 | nan      |
| baseline:rule              | T2_s12                |        1 | 0.1073 | nan      |
| baseline:rule              | T2_s12E               |        1 | 0.0691 | nan      |
| baseline:rule              | T2_s12E_fresh         |        1 | 0.1056 | nan      |
| baseline:rule              | T2_s12E_moderate_load |        1 | 0.0654 | nan      |
| baseline:rule              | T2_s12E_heavy_load    |        1 | 0.0436 | nan      |

## R12E contrasts (exploratory)

| set                   | contrast                                               |   diff |   p_exact_one_sided | note                                                    |
|:----------------------|:-------------------------------------------------------|-------:|--------------------:|:--------------------------------------------------------|
| T2_s12                | R12E > R12                                             | 0.0052 |              0.2179 | exploratory, not multiplicity-corrected                 |
| T2_s12                | R12E > A                                               | 0.0153 |              0.0615 | exploratory, not multiplicity-corrected                 |
| T2_s12E               | R12E > R12                                             | 0.0106 |              0.1237 | exploratory, not multiplicity-corrected                 |
| T2_s12E               | R12E > A                                               | 0.0248 |              0.0446 | exploratory, not multiplicity-corrected                 |
| T2_s12E_fresh         | R12E > R12                                             | 0.0053 |              0.1763 | exploratory, not multiplicity-corrected                 |
| T2_s12E_fresh         | R12E > A                                               | 0.018  |              0.0615 | exploratory, not multiplicity-corrected                 |
| T2_s12E_moderate_load | R12E > R12                                             | 0.0096 |              0.1965 | exploratory, not multiplicity-corrected                 |
| T2_s12E_moderate_load | R12E > A                                               | 0.0238 |              0.0716 | exploratory, not multiplicity-corrected                 |
| T2_s12E_heavy_load    | R12E > R12                                             | 0.0127 |              0.1088 | exploratory, not multiplicity-corrected                 |
| T2_s12E_heavy_load    | R12E > A                                               | 0.0307 |              0.0262 | exploratory, not multiplicity-corrected                 |
| T2_s12                | E2 non-inferiority: R12E - R12 lower 90% bound > -0.02 | 0.0052 |            nan      | bootstrap 5th percentile = -0.0049; non-inferior = True |
