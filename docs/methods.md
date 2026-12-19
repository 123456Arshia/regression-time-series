# Methods and interpretation

[Overview](../README.md) · [Original regression report](regression-report.pdf) · [Data dictionary](../data/README.md)

The study asks two questions. How does the conditional mean of the response vary with five predictors? After accounting for those predictors, how much predictive value remains in past outcomes?

The original [regression analysis](../notebooks/01_regression.ipynb) uses the full series. The [forecasting extension](../notebooks/02_forecasting.ipynb) fits models on the first 208 rows. The two analyses share the same input but estimate different quantities. The Python package reproduces both and adds sensitivity checks.

## Full-sample regression

With an intercept and five predictors, the baseline model is

$$
y_i = \beta_0 + \sum_{j=1}^5 \beta_j x_{ji} + \varepsilon_i.
$$

The strongest predictor correlation is 0.928 between $x_1$ and $x_2$. Their [variance inflation factors](../results/regression/vif.csv) are 7.35 and 7.31 in the additive model. Interpreting either coefficient while fixing its close correlate requires caution.

### Hypotheses and variable selection

The [Type II ANOVA](../results/regression/anova.csv) and [partial F test](../results/regression/f_tests.csv) both give $F(1,254)=0.149$ for dropping $x_4$ from the additive model, with $p=0.700$. [Forward, backward and stepwise search](../results/regression/selection_steps.csv) all retain $x_1,x_2,x_3,x_5$. Each step must decrease the Akaike information criterion (AIC) by more than $10^{-6}$. This search considers main effects only.

The [three linear contrasts](../results/regression/contrasts.csv) use the full OLS covariance matrix. For a restriction vector $c$, the conventional standard error is $\sqrt{c^\top \widehat{\mathrm{Var}}(\hat\beta)c}$. All three intervals below use the conventional covariance and nominal 95% coverage. The CSV also gives Bonferroni-adjusted p-values across the three tests.

| Contrast | Estimate | Interval |
|:--|--:|--:|
| $\beta_1-\beta_2$ | 3.102 | [1.535, 4.670] |
| $\beta_3+\beta_4$ | 0.876 | [0.581, 1.171] |
| $\beta_1+\beta_2+\beta_5$ | 1.580 | [1.187, 1.973] |

The joint test gives $F(3,254)=39.66$. These are algebraic restrictions on the fitted model. The lack of measurement units limits their substantive interpretation.

### Interaction and residual structure

The interaction specification retains all main effects and adds $(x_3-\bar x_3)(x_5-\bar x_5)$. Centering changes the interpretation of the main effects while preserving the fitted values because both main effects and the intercept are present.

| Response | Model | Rows | Adjusted R² | AIC |
|:--|:--|--:|--:|--:|
| Original | Additive | 260 | 0.3354 | 1151.84 |
| Original | Additive without $x_4$ | 260 | 0.3376 | 1149.99 |
| Original | Interaction | 260 | 0.4654 | 1096.22 |
| Original | Interaction without $x_4$ | 260 | 0.4669 | 1094.51 |

The [interaction coefficient](../results/regression/coefficients.csv) is 0.862 with an HC3 interval of [0.676, 1.047]. A one-unit increase in $x_5$ is associated with a 0.862-unit increase in the fitted slope of $x_3$. The estimate describes an association.

The [baseline diagnostics](../results/regression/diagnostics.csv) show marked departures from normal residuals (Anderson–Darling $p=1.17\times10^{-7}$). Breusch–Pagan gives $p=0.637$. Durbin–Watson is 1.676, and Ljung–Box gives $p=0.145$ and $0.171$ at lags 10 and 20. The latter tests provide limited evidence of serial correlation at those lags. They cannot establish independence. The interaction improves fit while the residuals still have heavy tails.

### Influence sensitivity

The report also fits $z=\log(y+s)$ with $s=1-\min(y)=8.971777$ and the centered interaction. The shift and centers use the full sample and are confined to explanatory analyses.

For a model with $k$ parameters including its intercept, the [screen](../results/regression/influence.csv) flags an observation if any of the following hold.

- The absolute externally studentized residual exceeds 3.
- Leverage exceeds $2k/n$.
- Cook’s distance exceeds $4/n$.

The additive baseline flags 14 observations. The full log-interaction fit independently flags 17. Only the second set is excluded in the one-pass sensitivity fit. A flag alone gives no evidence that the observation is erroneous.

The [retained fit](../results/regression/models.csv) has 243 observations, adjusted R² of 0.573 on the shifted-log scale and Anderson–Darling $p=0.018$. Inverse transformation uses $\exp(\hat z)-s$ without a smearing correction, so the predictions need not estimate the original-scale conditional mean. The corresponding 1.509 RMSE is in-sample and excludes the flagged observations. Ranking it against the 52-row forecast errors would conflate fitting, selection and prediction.

HC3 adjusts the covariance for heteroskedasticity and leverage. It does not correct for serial dependence, variable selection or outcome-dependent trimming. Treat the intervals as descriptive, particularly after screening. Compare AIC and adjusted R² only for the same response and sample.

## Chronological prediction

The train/test boundary is fixed at index 208. All 52 targets are scored on the original scale. For errors $e_t=\hat y_t-y_t$, RMSE is $\sqrt{\sum_t e_t^2/52}$, MAE is $\sum_t |e_t|/52$ and bias is the mean error. Both conditional models underpredict on average by about 0.65 in the [archive](../results/original_scores.csv). Percentage errors in the fresh exports are sensitive to small denominators.

- **Training mean and fixed persistence** repeat the training mean and $y_{207}$, respectively.
- **ARIMA** forecasts from outcomes through index 207.
- **OLS** fits an intercept and five slopes once and predicts using each observed test row of $X$.
- **SARIMAX** uses the same predictors and nonseasonal ARIMA errors. Forecast intervals condition on the realized predictor path. There is no seasonal component.
- **Rolling persistence** receives the preceding actual outcome at every step. Only this row in [metrics.csv](../results/forecast/metrics.csv) uses the rolling protocol.

A model for the future predictor path, or verified advance availability of each predictor, would be needed to treat conditional results as forecasts issued with information available at index 207 alone.

### Order selection and convergence

The training [augmented Dickey–Fuller test](../results/forecast/stationarity.csv) gives $p=2.27\times10^{-13}$, selecting $d=0$ under the original 5% rule. The level KPSS p-value exceeds the lookup table’s upper bound of 0.10. Each family searches all 16 pairs of $p,q$ between 0 and 3. The original rule selects the smallest finite training AIC within each family. No holdout errors enter that search.

The [grid](../results/forecast/grid.csv) records iterations, warning categories and convergence for every candidate. The original settings disable stationarity and invertibility constraints. Model initialization leaves between 204 and 207 effective likelihood observations, weakening the comparability of AIC across orders. These settings reproduce the original analysis and warrant caution about interpreting a selected order as optimal.

| SARIMAX run | Order | Convergence | RMSE | MAE |
|:--|:--|:--|--:|--:|
| Original saved predictions | (3,0,3) | Warning | 1.5443 | 1.2572 |
| Fresh fit, original search | (3,0,3) | Reached 50 iterations | 1.5432 | 1.2563 |
| Restrict grid to converged candidates | (0,0,3) | 22 iterations | 1.5693 | 1.3058 |
| Refit original order, allow 500 iterations | (3,0,3) | 94 iterations | 1.5419 | 1.2556 |

The last three rows are from the [reference run](../results/forecast/metrics.csv). Convergence status, iterations and the last decimals can vary with the numerical environment. The refit’s smallest MA root modulus is approximately 1.000001, very close to the invertibility boundary. Restricting selection to converged fits leaves only a 0.005 RMSE difference from OLS and slightly higher MAE.

[Residual diagnostics](../results/forecast/diagnostics.csv) provide both the original Ljung–Box checks and checks of standardized innovations after initialization with $p+q$ fitted degrees of freedom removed. The longer SARIMAX fit covers all 52 observations in its nominal 95% intervals, with mean width 8.96. Wide intervals and a single horizon limit conclusions about calibration.

### Reconciling the report with the forecasting notebook

The report’s Model A (§5.6.1) includes $x_3 x_5$ while the forecasting notebook’s OLS benchmark is additive. The package separately refits Model A on indices 0–207, retaining $x_4$, and verifies the reported 1.283 RMSE and 1.104 MAE. This refit uses no test responses to estimate coefficients. The interaction was explored with the full data, so its test error should be read as exploratory. The code does not apply full-sample trimming or response transformations in the forecasting pipeline.

## Follow-up analyses

These checks implement two extensions proposed in §6.3 of the report. They were added when preparing the repository. Neither changes the February results.

1. **Conditional slopes.** At the empirical 10th, 25th, 50th, 75th and 90th percentiles of $x_5$, estimate $\hat\beta_3+\hat\beta_{35}x_5$ under the uncentered model. The [pointwise HC3 intervals](../results/sensitivity/slopes.csv) include the covariance between these estimates. The slope ranges from −0.779 at the 10th percentile to 2.067 at the 90th.
2. **Expanding windows.** Fit on indices 0–155, 0–181, 0–207 and 0–233. Predict the next 26 observations at each origin, holding the fitted coefficients fixed within each block. Each test outcome is scored once. The candidate formulas were already informed by the full series, so the exercise measures sensitivity to the chosen window.

The [block predictions](../results/sensitivity/blocks.csv) include a simple residual correction to isolate one way that history could help. Given the residuals $r_t$ of each training regression, estimate $\rho$ by regressing $r_t$ on $r_{t-1}$ without an intercept. Add $\hat\rho^h r_T$ to the prediction for horizon $h$ after training index $T$. This keeps the OLS slopes unchanged and differs from jointly estimating SARIMAX.

| Regression | Pooled RMSE | With AR(1) residual correction |
|:--|--:|--:|
| Additive | 2.4042 | 2.4039 |
| With interaction | 2.1871 | 2.1865 |

Pooling uses all 104 squared errors before taking the square root. The interaction lowered RMSE in every [block](../results/sensitivity/scores.csv). The residual correction made little difference over these horizons. The four blocks reuse one series and overlap the original study, so they cannot establish generalization to another series.

## Reproduction details

The committed tables and plots were produced on macOS arm64 with Python 3.12.13. Numerical library versions are pinned in [pyproject.toml](../pyproject.toml). The original notebook exports are preserved separately because solver behavior can vary across platforms. Use the [README commands](../README.md#reproduce-the-study) from the repository root.

The [test suite](../tests/) independently recomputes least-squares estimates and HC3 uncertainty, verifies archived and refitted scores, checks all selection rules and changes test outcomes to detect accidental use of future information. The [workflow](../.github/workflows/reproduce.yml) reruns the analysis and both notebooks on Linux.
