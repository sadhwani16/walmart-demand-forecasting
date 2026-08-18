# Walmart Weekly Demand Forecasting

Forecasting weekly sales for 45 Walmart stores and 81 departments using the
[Kaggle store sales dataset](https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting):
421,570 rows covering 143 weeks (Feb 2010 to Oct 2012), about $6.74B in sales.

I built this to work through a forecasting problem properly rather than just fit a model and report
an R². The part I care about most isn't the models, it's the validation: I set up naive baselines
before anything else, then used rolling-origin cross-validation, and that combination ended up
overturning one of my own conclusions.

## Results

Everything below is on the same held-out window (the final 12 weeks, Aug–Oct 2012). Full table in
`outputs/model_results.csv`.

**Company-level series** (one weekly total, ~$47M a week):

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Prophet (with holidays) | $696,539 | **$770,012** | 1.51% |
| SARIMA(2,0,0)(1,0,0,52) | **$660,128** | $774,336 | **1.43%** |
| Seasonal naive (lag 52) | $974,642 | $1,160,987 | 2.12% |
| ARIMA + Fourier (K=16) | $1,113,751 | $1,411,652 | 2.44% |
| Last-value naive | $1,442,375 | $1,969,609 | 3.22% |

**Store-department level** (3,331 individual series, ~$16K a week each):

| Model | MAE | RMSE | WMAE |
|---|---|---|---|
| Random Forest | **$1,211** | **$2,526** | $1,293 |
| XGBoost | $1,221 | $2,613 | **$1,272** |
| Seasonal naive | $1,731 | $3,689 | $1,758 |
| Last-value naive | $2,356 | $5,127 | $2,290 |

Don't compare across the two tables. The targets differ by three orders of magnitude, and
aggregating 3,331 series cancels a lot of noise, so the company series is easier to forecast in
percentage terms. Notebook 05 handles this by summing the store-department forecasts up to a company
total and scoring that instead, which is a fair comparison. Prophet still wins on RMSE there
($770,012 vs $864,643 for summed XGBoost), but the summed tree models have the best WMAE of anything
I built.

## The three things worth reading

### 1. The holiday flag in this dataset is misleading

`Date` is the week-*ending* Friday, and Walmart's `IsHoliday` flag marks the week containing
Christmas Day. That's the dead week after everyone has finished shopping. The actual peak is the week
ending around 24 December, which runs **+70.8%** above a median week and is flagged `IsHoliday = False`.

So a model that trusts that flag will under-forecast the biggest, highest-margin week of the year and
over-forecast the week right after it. I ended up using week-of-year as the main seasonal signal and
treating the four holidays as separately-named effects, since the flag averages a strong Thanksgiving
(+36% against surrounding weeks) with a negative post-Christmas week (−8%) into a meaningless +8%.

### 2. Last year matters more than last week

The strongest autocorrelation in the series is at lag 52 (**+0.479**), not lag 1 (+0.337). This week
looks more like the same week last year than it does like last week.

That makes sense once you see the shape: the December spike is narrow, so the week before the peak
looks completely ordinary and no short lag can anticipate it. Three separate things agreed on this.
The ACF said it, SARIMA's fitted seasonal coefficient came out at 0.836 with a z-statistic around 25
(and neither short AR term was individually significant), and removing `sales_lag_52` from the tree
models cost 10% MAE.

### 3. Walk-forward validation changed my answer

SARIMA looked like my best model on the single held-out window: best MAE of anything, 33% better than
the baseline. Then I re-validated across five rolling time origins and it averaged **3.8% worse** than
seasonal naive, with the widest error spread of the three company models. It wins three folds and
falls apart on the one with only 83 weeks of training data, which makes sense because a 52-week
seasonal term needs a few annual cycles to pin down and there are only about 2.5 in this data.

| Company models, 4 clean folds | mean RMSE | vs baseline |
|---|---|---|
| Prophet | $1.72M | −16.0% |
| Seasonal naive | $2.05M | — |
| SARIMA | $2.13M | +3.8% worse |

If I'd stopped at one split I'd have shipped SARIMA. That's the main argument for the extra work.

## What I picked, and the catch

**XGBoost at store-department level for operational forecasting, Prophet at company level for
planning, and a seasonal-naive fallback for series with under a year of history.**

XGBoost wins on the metrics that map to actual cost. Across five rolling origins it has the best MAE
(1,582, +16.6% over baseline) and the best WMAE (1,756, +9.5%), and WMAE is the one that matters since
it weights holiday weeks 5× the way the business does. It also produces all 3,331 forecasts from one
fitted model using store size, type and department, which a per-series model can't see at all.

The catch, which I don't want to bury: **across folds both tree models are worse than seasonal naive
on RMSE** (XGBoost 4,389, Random Forest 4,317, baseline 4,045), and both lose the December fold
outright. The reason is a heavier error tail. On the 83-week fold Random Forest's RMSE hits 8,220
against the baseline's 3,842 while its MAE is basically tied, so it's a few large misses rather than
being uniformly worse. Across-fold RMSE standard deviation: baseline 546, XGBoost 2,163, Random Forest
2,380. Seasonal naive is mediocre but very predictable.

That's why the recommendation has a fallback rule attached instead of just naming a winner. It's also
worth saying that Random Forest is basically tied with XGBoost here: it won the final fold, has the
better tail, and is better on 52.6% of individual series. I went with XGBoost on across-fold MAE and
WMAE plus retraining cost, not a decisive accuracy gap.

Prophet stays for company-level work because it has the best company RMSE, it decomposes into trend +
seasonality + named holidays so you can actually show someone why a number moved, and you can add a
new holiday by adding a row instead of rebuilding a feature pipeline.

## Notebooks

| | |
|---|---|
| `01_eda.ipynb` | Trend, seasonality, holidays, missing data, ACF/PACF → which lags to build |
| `02_baseline.ipynb` | Time-based split, the metric function, and two naive baselines |
| `03_classical_models.ipynb` | Stationarity testing, SARIMA, Prophet with custom holidays |
| `04_ml_models.ipynb` | Feature engineering, walk-forward CV, Random Forest and XGBoost |
| `05_model_comparison.ipynb` | All models together, winner picked and saved |
| `06_STUDY_NOTES.ipynb` | Plain-English writeup of the whole thing |

They're committed with outputs, so all 18 figures and every table render on GitHub without running
anything.

## Code

```
src/config.py      paths, dataset constants, the fixed validation protocol
src/data_prep.py   load → merge → impute → aggregate
src/features.py    panel reindexing + leak-safe lag/rolling features
src/validation.py  time-based split and rolling-origin folds
src/baselines.py   seasonal-naive and last-value-naive
src/evaluate.py    one scoring function: MAE, RMSE, MAPE, MASE, WMAE
src/viz.py         shared plot style
```

Everything scores through `evaluate.regression_metrics()` so numbers from different notebooks stay
comparable. Each phase appends to `outputs/model_results.csv`.

## Things that went wrong (worth knowing about)

**Fitting on raw dollars silently fails.** SARIMA on values around 5×10⁷ doesn't converge and returns
a model barely better than predicting the mean, with no exception and nothing obviously wrong in the
output. In-sample RMSE was $4.54M against a series standard deviation of $5.66M. Fitting in millions
gave $1.77M. This one cost me real time, and it initially made me think the Fourier approach was
hopeless when the problem was numerical.

**`groupby().shift(1)` is wrong for lag features here.** It shifts by row position, not by time, so
wherever a series skips a week you silently get a value from two weeks earlier labelled "last week".
605 of 3,331 series (18.2%) have interior gaps, affecting 5,447 rows. The fix is reindexing every
series onto the complete weekly grid before lagging.

**MAPE picked the wrong model.** At store-department level it ranked seasonal naive *below* last-value
naive (537% vs 149%) while MAE, RMSE, WMAE and median APE all ranked it above. A few hundred
near-zero-sales rows produce percentage errors in the thousands and drag the mean around. I report
MAPE because everyone asks for it, but I make decisions on MAE, RMSE and WMAE.

**AIC pointed at the wrong differencing order.** In statsmodels' state-space form, differenced models
get diffuse initialisation and lose observations from the likelihood, so AIC drops for reasons that
have nothing to do with forecast quality. `D=1` models looked 134 AIC points better on average, but
every top model by held-out error had `D=0`. AIC is fine within a fixed differencing order, not
across them.

**Prophet's holiday coefficients aren't holiday effects.** Super Bowl came out at −9.9% when the EDA
measured +6.2%. Refitting with a less flexible yearly term moved it back to +8.0%, which identifies the
cause: the holiday terms and the yearly seasonality are partly collinear, and the data doesn't
determine how to split the credit between them. The terms still help accuracy, but you can't quote an
individual coefficient as "what Thanksgiving is worth".

**sklearn's `max_features` default cost 5× in runtime.** For regression it's `1.0`, meaning all 30
features are evaluated at every node. Switching to `"sqrt"` was five times faster and arguably more
correct, since trees that see every feature at every split are highly correlated with each other.

## Running it

```bash
pip install -r requirements.txt
python -m src.data_prep
```

Then run the notebooks in order. `01_eda.ipynb` rebuilds the processed data if it's missing, so a
fresh clone works without manual steps. Note that `04_ml_models.ipynb` takes about 40 minutes, mostly
the Random Forest grid over 380k rows.

Four generated files aren't committed because they're over 50MB and reproducible:

| File | Size | Rebuild with |
|---|---|---|
| `data/processed/weekly_sales_clean.csv` | 53MB | `python -m src.data_prep` |
| `outputs/models/sarima_company.pkl` | 57MB | notebook 03 |
| `outputs/models/xgb_store_dept.json` | 52MB | notebook 04 |
| `outputs/models/winner_xgboost_store_dept.json` | 52MB | notebook 05 |

The small useful ones are committed: the scoreboard, the winning model's card (hyperparameters,
held-out metrics, known limitations), the Prophet model, and all the figures.

## What I'd do next

Three things, in order of how much I think they'd matter:

1. **Get a test window that includes December.** The held-out window here is Aug–Oct, which I measured
   as flattering models by roughly 40% relative to a five-fold mean. Every headline number inherits
   that optimism.
2. **Quantile forecasts instead of point forecasts.** Inventory decisions are asymmetric — a stockout
   in week 51 costs far more than carrying a bit of extra stock — so what a planner actually needs is
   a p90, not a mean.
3. **Train on WMAE directly** rather than only evaluating with it, so the model optimises the thing
   the business is measured on.
