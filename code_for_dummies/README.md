# Yogurt switching and dynamic pricing

This is a readable implementation of the pooled shopping-week exercise and its two-period theory. Its structure follows PS4. Open a driver first to see the order of operations, then open the named section when you want to follow a calculation. Each section includes its own calculations and output. The files contain the working implementations, including the objective and price solver. The shared research-server policy is imported from the main repository.

## 1. Where to start

| Driver | Section | Main function | What you get |
| --- | --- | --- | --- |
| `empirics.py` | `data.py` | `clean_data` | Cleaned and matched purchase inputs on the server |
| `empirics.py` | `summary.py` | `summarize` | Shopping, flavor, and sample audits, figures, and the labeled estimation sample |
| `empirics.py` | `estimation.py` | `estimate` | Parameters, likelihood diagnostics, and observed initial-state counts |
| `empirics.py` | `pricing.py` | `price_yogurt` | Common-price and separate-flavor reports, policies, and welfare tables |
| `theory.py` | `theory_math.py` | `write_math` | Algebra checked by SymPy, in text and LaTeX |
| `theory.py` | `theory_simulation.py` | `simulate` | Theory results over a type grid and under two information regimes |

The empirics driver uses the currently specified no-habit category-switching model. The controlled novelty and discount exercises used in the draft have their own existing launcher, `shell_files/run_yogurt_draft_refresh.sh`. Theory uses assumed inputs. It shares the price solver with the empirical pricing section, and labels its inputs as illustrative.

## 2. Running the drivers

Use the checkout’s dependencies, listed in `Code/final_simple/requirements.txt`. The empirical partition writer uses Polars 2.0 or later. A Python environment with NumPy, pandas, Polars, PyArrow, SciPy, Matplotlib, SymPy, and Jinja2 is sufficient for these two drivers.

Theory runs locally. From the repo root, choose a new output directory.

```bash
python3 code_for_dummies/theory.py --output /tmp/yogurt-theory-demo
```

To change the assumed model, add flags such as `--alpha -1.2 --beta 1.8 --gamma-sd 0.8`. The defaults are in `theory.py`. The math files show symbolic expressions. The simulation files show the same economic relationships evaluated at specified numbers.

Empirics runs inside an allocated research-server job. From the server checkout, point the driver at a fresh directory on research scratch.

```bash
python3 -u code_for_dummies/empirics.py \
  --output "/scratch/dtm63837/Kilts_Panel/rebuilds/readable_${SLURM_JOB_ID}" \
  --workers "${SLURM_CPUS_PER_TASK:-1}"
```

The default starts from the completed merge and retail match in `run_49942107`. It still regenerates summaries, rebuilds the labels, re-estimates, and reprices. Add `--build-data` to run the full raw-to-matched data section in a fresh output tree. You can use `--data-dir` to select a different existing server build, `--reference` to point to its descriptor reference, and `--generic-start` to start the optimizer without the previous estimates. A previous estimate supplies a starting vector. The new objective is evaluated on the rebuilt sample.

Bring back only the `RESULTS_ONLY` subfolder. The other server directories contain protected research records, lookup files, or temporary data. Estimation keeps the data in memory and writes population estimates and aggregate diagnostics. An estimate at an optimizer bound is saved with a flag for review before pricing.

## 3. Python syntax you will see

**A function takes inputs and returns an object.** In `solve_distribution(gamma, weights, h0, alpha, beta, delta)`, the first two arguments are arrays, `h0` is a string, and the last three are numbers. The return value is a dictionary. `result["p1"]` gets one named item. Passing a function by name, as in `minimize(objective, ...)`, lets another function call it repeatedly with proposed parameters.

**Names refer to objects.** `table = pd.read_csv(path)` creates a table and binds the name `table` to it. `table["price"]` selects one column. `table.loc[mask, "price"]` selects that column for the rows where the Boolean mask is true. `value.copy()` makes a separate object before edits where the original is still needed.

**A colon starts an indented block.** A loop such as `for history in ("j", "0"):` executes its block twice. An `if` checks a condition. `if __name__ == "__main__":` starts the driver only when you execute that file. Importing it gives access to functions without running the pipeline.

**Paths are objects too.** `output / "fit_summary.json"` joins a directory with a filename. `mkdir(parents=True)` creates intervening directories and raises if the target already exists. A `with` block closes a file or cleans up a scratch subdirectory when the block ends. `f"{amount:.2f}"` formats a number for display. It leaves its value intact.

**Tables, arrays, and expressions serve different jobs.** Polars handles large data scans and joins. pandas handles small named result tables and some grouped weekly preparation. NumPy holds dense arrays for numerical work. SymPy holds exact expressions in named symbols. The same-looking `+` can mean numeric addition, a symbolic sum, or a deferred operation on a column, depending on the inputs.

## 4. Data and summary statistics

The panel is the record of observed shopping. The retail extract contributes store-week UPC price quotes. `data.py` converts delimited files to Parquet, selects relevant columns, combines years, joins purchase lines with trips, panelists and product metadata, and keeps the retail yogurt modules. The final match uses **year, Saturday week ending, UPC, and store**. That key says which quote applies to a purchased item. A weak key can duplicate purchase lines or attach the wrong quote, so the code checks counts, missing keys, and coverage.

In Polars, `pl.scan_parquet(path)` creates a lazy scan. `.select(...)` projects columns, `.filter(...)` narrows rows, and `.with_columns(...)` adds expressions. `.collect(engine="streaming")` asks Polars to execute the plan. `.sink_parquet(...)` executes it into a server file. For a join, the left side is the anchor, the join keys state what an observation means, and `how` controls which rows survive. A **semi join** keeps rows whose key exists on the right and adds no columns. It is useful when keeping a household cohort without repeating the records.

In `summary.py`, hash partitions keep each household’s records together while making large aggregations manageable. Shopping frequency is calculated from all-category trips and recorded shopping weeks for both comparison cohorts. A week is observed only when a shopping record exists. The yogurt flavor heatmap uses adjacent calendar weeks with single-flavor baskets. Its row percentages answer “given the previous flavor, what is the next flavor among eligible pairs?” The separate category transition table uses consecutive **observed shopping** weeks and includes no-yogurt outcomes.

A package share is total packages of a flavor divided by all packages. The household Herfindahl measure is the sum of squared flavor shares within that household, so a household concentrated in one flavor has HHI of one. The histogram weights each household equally. The broad flavor rules assign catalog shorthand, cherries, and berry blends to berry. Açaí, goji, pomegranate, and rhubarb do not themselves trigger berry. A blend can still qualify through a separate berry ingredient. The detailed labels and conflict audit stay available on the server.

## 5. NumPy and SciPy in the estimator

Read `prepare_estimation_data`, then `objective`, then `estimate`. The unit is one observed shopping week. The outcome is `1` if any yogurt was purchased and `0` otherwise. The first observed week establishes history. A calendar gap is skipped. The observed shopping calendar and quantity coverage distinguish true zeros from yogurt purchases lacking a matched retail row. Quotes produce a flavor-specific menu at the exposure store, using a same-week DMA average where available. Each likelihood week needs a usable menu and a known previous state. Building histories first preserves the actual previous choice when its prices are missing.

### Shapes, indexing, and broadcasting

With `N` scored weeks, `H` households, and `J=3` yogurt groups, `data["prices"].shape` is `(N, 3)`. `data["purchase"]`, `data["history_sign"]`, and `data["hh"]` each have length `N`. The household index is an internal integer running from zero to `H-1`. It never needs to appear in a result table.

`np.array([0., beta_berry, beta_plain])` lists the flavor increments relative to other yogurt. Adding this length-three vector to an `(N, 3)` array repeats it across weeks. `sign[:, None]` turns a length-`N` vector into an `(N, 1)` column so it can be applied to all three flavor utilities for each week. `array[:, 1]` reads column two, because indexing starts at zero. `sum(axis=1)` sums across columns within a row. `weights @ values` is a dot product, which gives a weighted sum when both inputs are vectors.

### Probability and simulated likelihood

For household type `(alpha_i, gamma_i)` and flavor `j`, the relative utility is

```text
u_j = beta_0 + beta_j + alpha_i * price_j + gamma_i * history_sign
```

`history_sign` equals −1 after yogurt and +1 after no yogurt. `alpha_i = -exp(mu_alpha + sd_alpha*z_alpha)` restricts price sensitivity to be negative. `gamma_i = mu_gamma + sd_gamma*z_gamma` can have either sign. Positive gamma favors switching. The inside probability sums the three logit flavor probabilities. One number contributes to the likelihood per week:

```text
y * log(P(any yogurt)) + (1 - y) * log(P(no yogurt))
```

Neither the number of packages nor the selected flavor determines the likelihood outcome. Flavor intercepts enter through the inclusive value `log(sum(exp(u_j)))`. `logsumexp` subtracts the maximum before exponentiating, then adds it back. This is an algebraically equivalent way to avoid numeric overflow. `np.bincount(hh, weights=ll, minlength=H)` adds weekly log probabilities within each household. Each draw is a persistent type for the whole history. Average the household likelihood *across draws after combining the weekly likelihoods*. Averaging probabilities over types first would change the model.

`default_rng(seed)` makes the simulation reproducible. The draws are antithetic, so each normal draw has a paired negative draw. The same draws are used when comparing candidate parameters, which keeps the objective stable. With multiple workers the program splits by whole households and combines mean scores by household count.

### Optimization and fit checks

`scipy.optimize.minimize` is a minimizer, so the function returns the **negative** mean household log likelihood. With `jac=True`, it also returns its gradient, a vector of partial derivatives in parameter order. `L-BFGS-B` applies box bounds, including nonnegative standard deviations. A quick low-draw fit supplies a starting point. The final fit uses the full draw count and multiple starts. `result.x` holds the coefficients, `result.fun` the objective, `result.jac` the gradient, and `result.success` the optimizer status. A constrained optimum can have a nonzero raw gradient. The fit output flags parameters near bounds. The comparison of fitted and observed purchase shares by history is an aggregate fit diagnostic. These outputs are point estimates rather than standard-error calculations.

## 6. Pricing, integration, and welfare

Read `solve_distribution` first. The terminal problem in each history chooses a nonnegative price to maximize expected revenue under the assigned gamma distribution. Once both terminal prices are fixed, the period-one objective at price `p` is

```text
E[p*q1 + delta*(q1*R2_after_yogurt + (1-q1)*R2_after_no_yogurt)]
```

Each persistent type contributes its own purchase probability and continuation revenues. Their product must be averaged by type. Multiplying separate averages discards their covariance. Both prices are chosen over a nonnegative domain. A grid finds candidate peaks, a golden-section search refines each peak, and a wider search checks the objective value. `solve` also checks the separate flavor price derivatives. At the floor, a derivative pointing toward higher profit from a feasible price increase signals a problem. An interior derivative should be near zero.

`leggauss(21)` produces quadrature points and weights on `[-1,1]`. Map them into each quintile’s probability interval, then apply `NormalDist.inv_cdf` to obtain gamma. The weights sum to one across all five quintiles. The Uniform firm conditions on history with this full distribution. The Informed firm conditions on the same history and the observed quintile. Both keep those type weights fixed in period two. The first recorded shopping week initializes the empirical pricing exercise. The two priced weeks occur after it and their choices are model-generated. For pooled reporting, the two initial histories are weighted by their fitted sample counts.

Price sensitivity is fixed at the fitted population mean, `-exp(mu + sd**2 / 2)`. The fitted beta vector is held fixed. With one owner, a common fixed alpha, equal zero costs, and transitions defined by yogurt participation, equal flavor prices can solve the separate-price problem as well. One way to see it is to hold the inclusive value fixed. The split of demand across flavors affects revenue, and the common price attains the best split given that inclusive value. The three beta terms still determine how attractive each flavor is. Both price structures get separate figures and tables.

Expected experienced consumer surplus uses the utility log-sum divided by `abs(alpha)`. The code retains the history-dependent outside utility when evaluating welfare because a common utility shift cancels in the logit probabilities but changes experienced utility. Zero marginal cost makes revenue equal profit. Welfare is consumer surplus plus profit. Percentage changes use `100 * (informed - uniform) / abs(uniform)`. Zero baseline cells are undefined.

## 7. SymPy and numerical theory

In `theory_math.py`, `sp.symbols` creates named algebraic unknowns. `sp.diff(expression, p)` differentiates with respect to price, holding the other symbols fixed. `.subs({p: p2j, h: -1})` substitutes both the price and the prior history. `sp.simplify(left - right) == 0` checks an identity. `sp.latex` translates the symbolic expression into LaTeX.

Let `q = expit(beta + alpha*p + gamma*h)`. Its derivative is `alpha*q*(1-q)`. The terminal profit derivative is therefore `q + (p-c)*alpha*q*(1-q)`. In period one, the coefficient on the share becomes `p-c + delta*(R2j-R20)`. That continuation term is the incentive to move consumers into a different history. These expressions characterize interior solutions. The numerical solver also checks the price floor.

In `theory_simulation.py`, `np.linspace(-3,3,121)` creates an evenly spaced gamma grid for known-type comparative statics. The theory evaluates conditional profits on each realized first-choice path. It uses that same path at gamma zero as the denominator for the percentage comparison. The information simulation uses normal quadrature over an illustrative population. It reports prices by quintile and changes in welfare and revenue relative to the uniform policy. There is no observed-sample weighting in the theoretical exercise.

## 8. Reading the graphics code

`fig, axes = plt.subplots(2, 3)` makes a figure grid. `axes[0]` points to the top row, and `axis.bar(x, y)` plots the data belonging to that panel. `axis.axhline(0)` marks no change. `fig.savefig(path)` writes the PDF or PNG and `plt.close(fig)` frees memory. Look immediately above the plot for the table that supplies its data and the line that names the baseline. Tables and plots use the same underlying quantities.

## 9. Paths, imports, and the research-server guard

### Follow the path from the file to the project

`__file__` is Python's name for the current source filename. `Path(__file__)` turns it into an object with filesystem operations. `.resolve()` produces an absolute path and resolves symbolic links. `.parents[0]` is the containing directory, `code_for_dummies`; `.parents[1]` is the repository root. The scripts use this relationship to find the shared policy regardless of the directory from which you launch Python.

`sys.path` is Python's ordered list of import directories. `sys.path.insert(0, str(PROJECT / "Code/privacy"))` puts the policy directory at the beginning of that list. `from server_data_policy import ...` then imports the project's existing checks. The import path tells Python where to find source code. It does not grant permission to open data.

| Syntax | Meaning here |
| --- | --- |
| `Path("results") / "summary.csv"` | Join a directory and filename. A relative path is interpreted from the working directory. |
| `path.name`, `path.stem`, `path.suffix` | Filename, filename without its final extension, and final extension. |
| `path.parent`, `path.parents[1]` | One and two directory levels up, respectively. |
| `path.glob("*.parquet")` | Iterate over matching paths in one directory. The pattern concerns names; it does not read purchase rows. |
| `path.is_file()`, `path.exists()` | Test for a file or for any filesystem entry. |
| `path.resolve().is_relative_to(root)` | Check whether the resolved path lies below a root. Resolve it first so a symlink cannot disguise the destination. |
| `path.mkdir(parents=True, exist_ok=True)` | Create a directory and missing parents; accept an existing directory. The run drivers omit `exist_ok=True` on the top-level output to prevent overwriting a previous run. |
| `path.read_text()`, `path.write_text(text)` | Read or write a text file in one call. The code uses them for generated metadata and LaTeX. A write replaces an existing file, so the driver writes into a fresh run directory. |
| `with tempfile.TemporaryDirectory(dir=output) as temporary:` | Make a scratch directory for the block. Python removes it when the block ends, including on an ordinary exception. Empirical checkpoints are created inside server scratch. |
| `os.replace(new, old)` | Move a completed temporary file into place in one filesystem operation. The data section uses this on the panel it just created in its fresh build directory. |

### What the decorator does

```python
@server_only
def summarize(args, output):
    ...
```

A decorator takes a function and returns a function. The example is equivalent to defining `summarize` and then assigning `summarize = server_only(summarize)`. When you call it, the wrapper runs the guard first. Only if the guard passes does it call the original function with your arguments. Defining or importing the function does not run its body.

- `require_server()` checks the environment before empirical work starts. The shared policy requires Linux and the research scratch root. It raises `PermissionError` on the laptop.
- `require_data_path(path)` checks an individual resolved path. The policy requires empirical paths to stay under the research scratch root and outside the checkout.
- `@server_only` combines the environment check with automatic path checks for recognized argument names, including recognized fields on `args` or `settings`. If a path is formed inside a function or has a name the decorator does not recognize, you will see explicit `require_data_path(...)` calls.
- Pure functions such as `objective`, `derive`, and `solve_distribution` calculate from objects already supplied. The theory driver can call them locally using assumed numbers. The empirical loader is guarded at the point where protected records are read.

## 10. Python reference for the rest of the code

| Construct | How to read it |
| --- | --- |
| `argparse.ArgumentParser` and `add_argument` | Define command-line switches. `type=Path` converts the provided text into a path. `action="store_true"` turns a flag into a Boolean. `parse_args()` returns named values, such as `args.output`. |
| `SimpleNamespace(sample=..., panel=...)` | Put related options in one small object. Access them as attributes, such as `settings.sample`. The format keeps the drivers readable without requiring a class for each section. |
| `None`, `is None`, and `getattr(args, "name", default)` | `None` means no value was supplied. `getattr` gets a named attribute, using the default if it is absent. Explicit `is None` tests distinguish missing values from zero or false. |
| `a, b = values`, `zip(a, b)`, and `enumerate(a)` | Unpack a fixed number of values, pair items side by side, or add a zero-based index to a loop. |
| `[f(x) for x in values if condition]` | Build a list by looping, keeping items that satisfy the condition. A dictionary comprehension writes a key and value for each retained item. |
| `*prices` and `**values` | Expand a sequence into positional function arguments or unpack a dictionary by key. The welfare call expands the three ordered offers into its three price arguments. |
| `and` / `or` versus `&` / `\|` / `~` | The first pair combines ordinary conditions. The second set combines or negates masks element by element. Put each comparison in parentheses when building a mask. |
| `raise ValueError(...)`, `try ... except`, and `finally` | Stop for an invalid input, handle an expected failure, or guarantee cleanup. In optimization, a failed solver status is checked separately from a Python exception. |
| `@contextmanager` and `yield` | Set up a resource before entering a `with` block, then clean up after exit. `parallel_objective` starts a server process pool, temporarily uses a parallel evaluator, then restores the serial evaluator and closes the pool. |
| `multiprocessing` and `pool.map` | Give independent score blocks to workers. Linux fork lets workers start from the parent process's in-memory state. Each task returns a score, gradient, and group count. The same household never gets split over workers. |
| `with PdfPages(path) as packet` | Open a multipage PDF writer. `packet.savefig(fig)` appends a page and leaving the block finishes the document. |
| `json.dumps(mapping, indent=2)` | Produce readable metadata text from a dictionary. CSV stores rows and columns instead, Parquet stores typed columns, and LaTeX stores document-ready tables or equations. |
| `np.nan`, `isfinite`, and `np.testing.assert_allclose` | Represent an undefined number, test for finite values, and verify numerical agreement to a tolerance. The price solver's derivative and objective checks use tolerances because floating-point arithmetic is approximate. |

### Follow a result backward

- **Household shopping table** → `shopping_comparison` → `household_summary` → `scan_purchases`. Follow the two cohort masks to see which households enter each column.
- **Flavor figure or HHI** → `make_figures` or `make_hhi_figures` → `flavor_summaries` → `yogurt_weeks` → `flavor_reference`. Follow the denominator to distinguish packages, baskets, and households.
- **Demand coefficient** → `estimate` → `objective` → `prepare_estimation_data` → `load_observed_weeks`. Trace one coefficient from its position in `PARAMETERS` to its utility term and score.
- **Welfare or revenue bar** → `price_yogurt` → `outcomes` → `probabilities` → `solve` and `solve_distribution`. Trace the price path, the two transition probabilities, and the baseline used for the percentage.
- **Theory figure or equation** → `simulate_known_types`, `simulate_information`, or `derive`. The simulation saves the figure's underlying table so you can inspect the numbers independently of the plotting commands.
