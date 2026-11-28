# What the novelty-only estimation script does

The estimation answers a question about the shopping data: **what mix of customer preferences would make the purchases we observe most plausible?** It produces estimates of demand. The later pricing script uses those estimates to compare two pricing policies.

The job launcher is [run_novelty_only.sh](../../../final_simple/server/run_novelty_only.sh). The estimator is [estimate.py](../../../final_simple/experiments/estimate.py). This guide describes its three-flavor novelty-only run.

## 1. The shell script starts the job

When you submit the shell script with `sbatch`, you give it a previous fit folder containing `fit.json`. The shell script opens that file to find the prepared yogurt data, the flavor reference, the full shopping panel, and the earlier run settings. The model is estimated again from those inputs. If the saved settings lack a panel path, pass the path to `merged_panel.parquet` as a third argument.

The word `controlled` tells the launcher to include the price control. The word `no_control` runs demand estimation without that control. The job creates a new folder with its job number in the name. The log prints the exact path on the line beginning `Running novelty-only estimation`.

## 2. It builds a record for each usable shopping week

The script puts yogurt purchases into three groups: plain, berry, and other. For example, if a one-person household bought two plain packages and one berry package in the same week, those give weekly counts of two and one. It uses the full shopping panel to find weeks when these households shopped but bought no yogurt. Weeks with missing data needed by the model can be dropped. A household needs at least two usable weeks.

The model needs a price for each available flavor, including flavors the household passed up. It builds store-week prices from the available price quotes rather than using only the prices a household paid. It can use a market-week price to fill a missing store price for a week with no yogurt purchases.

The estimator uses weekly package counts. With the default weekly capacity of seven, three yogurt packages leave four counts for the outside option. A shopping week with no yogurt has seven outside counts under that convention.

## 3. It measures how different each flavor is from the previous basket

Suppose last week a household bought three packages of plain and one package of berry. Plain was 75% of the basket, berry was 25%, and other was 0%. In the next week the novelty values are 0.25 for plain, 0.75 for berry, and 1 for other. A flavor makes a larger break from the previous basket when it had a smaller share of that basket.

This rule uses the prior calendar week when it is available and adjacent. A previous week with no yogurt gives zero novelty to all flavors. The novelty-only model also omits a separate effect from accumulated purchases over a longer history.

The script estimates how shoppers respond to novelty. A positive switching coefficient means the shopper tends to prefer flavors less represented in the previous basket. A negative coefficient means the shopper tends to prefer flavors more represented in it. The model lets that preference vary across households.

## 4. It builds the price control

In a controlled run, the script builds a separate comparison price for each flavor. For a household's plain-yogurt price, it takes the same week's plain prices in other designated market areas, called DMAs. It first averages the quotes within each DMA and then averages those DMA means. Each covered comparison DMA gets equal weight. It repeats this for berry and other.

The first stage is a regression that predicts each local flavor price using its other-market comparison price, market and week effects, and the novelty measures. The difference between the observed and predicted price is called the *residual*. The shopping model includes that residual alongside the actual price. They enter as separate terms. The interpretation of the control depends on whether the other-market price gives a credible source of variation in local prices.

## 5. It searches for demand estimates

The model compares the chance of buying plain, berry, other, or choosing outside. Flavor tastes set a starting preference for each alternative. Prices and novelty change that preference. In the controlled run, the first-stage residual also enters the calculation.

The script tries many possible values for the average taste for novelty and for how much it varies across shoppers. It also estimates how much shoppers respond to price and how much price sensitivity varies. The price coefficient is always negative. The script estimates the distribution on a log scale and then converts it back into the original price-coefficient units for reporting.

For every proposed set of estimates, the script calculates how plausible each household's full record is across a range of possible household types. A given type keeps the same preferences across weeks. The script averages over the possible types and uses the combined fit to choose the estimates. It repeats the search from several starting guesses and keeps the best run that converged, if there is one.

## 6. It saves the results

| File | What it tells you |
| --- | --- |
| `first_stage.csv` | How the other-market price relates to each local flavor price in the controlled run. It includes the coefficient, clustered standard error, and fit diagnostics. |
| `estimates.csv` | The final demand estimates and any standard errors the script was able to compute. The `price_control` row is the coefficient on the first-stage residual. |
| `point_estimates.csv` | The coefficient estimates and an indicator for estimates near a search bound. |
| `transformed_alpha.csv` | The average price coefficient and how much it varies across households, both in the original price-coefficient units. |
| `fit.json` | Whether the fit converged, the settings used, and the number of households and weeks. The script writes it last. |

If the log prints that Start 3 finished, there may still be a wait for standard errors. For the pricing job, use the **new** controlled estimation folder and check that its `fit.json` says `"converged": true`. The estimator keeps the underlying shopping records on the research server.
