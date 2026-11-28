# What the simulated-discount pricing script does

The pricing script asks **what would happen if a firm selling plain yogurt could set discounts using a shopper's switching group as well as their last choice?** It compares that policy with a firm that uses the last choice alone. A household never needs to be assigned a switching group from the shopping records.

The launcher is [run_simulated_discount_pricing.sh](run_simulated_discount_pricing.sh). The model is in [empirical_simulated_discount_pricing.py](empirical_simulated_discount_pricing.py). The [README](README.md) has the run commands and exact file names.

## 1. It opens the finished demand estimates

The script takes three ingredients from estimation:

- **Taste for plain yogurt.** It combines the estimated general taste for yogurt with the estimated difference for plain.
- **Price sensitivity.** It uses the fitted average price coefficient for everyone in this exercise.
- **Switching preferences.** It uses the fitted average and spread to represent a population ranging from shoppers who prefer repeat purchases to shoppers who prefer switching.

The estimated demand model measures switching across yogurt flavors. The pricing model simplifies that idea to a shopper choosing plain or anything else. It uses the estimated switching distribution in that simplified model. A week of berry, other yogurt, or no yogurt all count as outside in the pricing exercise. The first-stage residual affects the estimated coefficients through demand estimation and does not appear separately in the pricing utility.

## 2. It builds five equally sized groups of simulated shoppers

Picture lining up the fitted population from the lowest to the highest switching preference. The script leaves out the lowest 5% and highest 5%, then divides the middle into five equally sized groups. These are the quintiles, labeled Q1 through Q5.

By default the script uses 25 representative types in each group. Types in the same group still respond differently to a price. A simulated shopper keeps the same preference in both periods.

## 3. It finds pairs of observed baseline prices

The baseline prices come from the Nielsen estimation panel. For example, a store might have a plain-yogurt menu price of $2.00 in one week and $2.30 the next. Those two prices make one environment for the two-period exercise.

If ten households saw the same $2.00 menu price at that store in the first week, the script counts that store-week once. It pairs prices from the **same store one week apart**. It excludes invalid prices and can exclude prices filled in by market averages when the input marks them. If it finds many different pairs, it uses a reproducible selection of representative pairs and records the weight each pair carries. Both pricing policies use the same pairs and weights.

## 4. It chooses discounts by working backward

The firm can lower the price from its observed baseline. At a $2.00 baseline, a 25% discount means a $1.50 price. The default cap allows discounts up to 100%.

1. **Solve period two first.** Try prices after a shopper bought plain and after they chose outside. For each history, keep the price that earns the most expected revenue for the types the firm is pricing to.
2. **Solve period one second.** Try each period-one price and count both the revenue from that period and the expected revenue from period two. A lower first-period price can increase the chance that the shopper reaches period two with a plain purchase in their history.

Under **common-discount pricing**, the firm uses the full fitted population to price at each history in each baseline environment. Under **quintile-targeted discount pricing**, the firm solves that same problem separately for each quintile. It knows the group but still averages over the types within that group. The firm keeps its type weights fixed in period two.

Common-discount pricing means shoppers in the same price environment and with the same history get the same discount. A shopper in a different price environment can end up with a different dollar price.

## 5. It calculates what would happen under each policy

Suppose a shopper has a 30% chance of buying plain in period one at the chosen price. The script gives 30% weight to what happens in period two after plain, and 70% weight to what happens after choosing outside. It does this for every shopper type at each baseline price pair. Each of the two policies generates its own purchase probabilities.

The script calculates those averages directly. It uses observed prices, but the purchase paths come from the model. It does this twice from the same starting history and with the same types and baseline prices, once per pricing policy. It also repeats the whole exercise for the two starting histories: initially plain and initially outside.

## 6. It compares revenue and welfare

- **Revenue** is the price multiplied by the chance of a plain purchase, summed across the two periods. At zero marginal cost this is also the plain firm's profit.
- **Consumer surplus** measures, in dollars, the benefit of having the choice to buy plain at the policy price relative to having only the outside option.
- **Total welfare** is consumer surplus plus profit in this two-choice model.

Each table compares the targeted result with the common result. The dollar change subtracts common from targeted. The percentage change divides that difference by the absolute common result. When the common result is zero, the percentage is undefined.

## What to open first

| File | What to look at |
| --- | --- |
| `baseline_price_summary.csv` | How many direct menu prices were used and how those prices are distributed. |
| `aggregate_welfare.csv` | The overall change in consumer surplus, profit, and total welfare. The pooled result gives equal weight to the two starting histories. |
| `welfare_by_initial_state.csv` | Whether starting in plain versus outside changes the comparison. |
| `optimal_discounts.pdf` and `optimal_offered_prices.pdf` | How the firm prices at each of the four decisions. The first is in discount percentages and the second is in dollars. |
| `welfare_percentage_changes.pdf` and `welfare_dollar_changes.pdf` | How the two policies compare for each quintile and starting history. Read the percentage and dollar figures together to see the size of the change. |
| `run_notes.json` | Which calibration and settings the job used. |
