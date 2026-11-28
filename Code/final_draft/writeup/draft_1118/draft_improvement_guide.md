# Draft Improvement Rubric & Diagnostic Guide

**Paper Title:** *Optimal Pricing with Preferences for Product Switching*  
**Target Audience:** A smart but naive economist (fluent in price theory, dynamic programming, and econometrics, but unfamiliar with this specific setup, bespoke notation, or grocery category idiosyncrasies).  
**Tone & Style Goal:** Authentic Industrial Organization paper—leading with economic trade-offs, institutional logic, and market mechanisms, rather than reading like a software technical manual or an overly verbose survey.

---

## 1. Foundational Conceptual Pivot: Framing for Economists

### The Vocabulary Shift: Eliminate "Novelty" and "Habit"
* **The Problem:** Readers and seminar audiences get bogged down by psychological or behavioral connotations of "novelty" and "habit" (e.g., asking whether it requires capital stock accumulation, sensory adaptation, or neurological addiction).
* **The IO Solution:** Frame strictly around **switching preferences**, **switching costs vs. switching benefits**, and **state-dependent demand**.
  - Instead of "habit-former," write: *a consumer with switching aversion* or *a consumer with an intrinsic preference for repeat purchasing / persistence*.
  - Instead of "novelty-seeker," write: *a consumer with a positive taste for switching / product rotation*.
  - Instead of "habit vs. novelty distribution," write: *the distribution of intrinsic switching preferences ($\gamma_i$)*.

### Manual vs. IO Paper: Where "Touch" Matters
* An engineering manual lists equations and parameters as operational specifications.
* An **IO paper** builds narrative tension around an **unresolved market trade-off**:
  1. *The Firm's Dynamic Dilemma:* How does a firm balance using low prices today to induce hesitant consumers to switch, versus setting high markups today to harvest consumers who are already attached?
  2. *The Informational Friction:* Why is observing purchase history alone not enough? (History reveals *what* the consumer chose, but masks *why*—a purchase could reflect an attached repeat buyer or a variety rotator who will leave next week).
  3. *The Welfare Paradox:* Why price discrimination does not simply harm consumers. In dynamic markets with switching preferences, targeting can compel the firm to expand output via aggressive introductory discounts, making prospective buyers strictly better off.

---

## 2. Abstract Diagnostic & Feedback Rubric

### What Was Wrong With the Previous Drafts
1. **Mathematical notation & undefined variables:** Using symbols ($\mu_\gamma$, $\sigma_\gamma$, $\alpha_i$) in an abstract forces the reader to decode notation before understanding the paper. An abstract must be 100% self-contained English.
2. **Technical jargon over economic stakes:** Stating estimation algorithms (e.g., "128 antithetic draws") in an abstract reads like a coding log. An abstract must prioritize the *question*, the *economic mechanism*, and the *substantive finding*.

### The 4-Part IO Abstract Rubric
To write an abstract that captures an IO economist's attention, structure it around four clear sentences/beats:

1. **The Core Question / Tension:**
   - *Prompt:* What is the dynamic pricing dilemma when consumers differ in how much they like or dislike switching products?
   - *Example Beat:* In repeated purchase markets, firms frequently condition prices on past customer choices, yet standard models assume consumers have identical switching costs.
2. **The Setting & Empirical Strategy:**
   - *Prompt:* How do you bridge theory and real-world behavior?
   - *Example Beat:* I develop a dynamic monopoly pricing model where consumers have heterogeneous preferences for switching between the firm's product and outside alternatives, and calibrate it using random-coefficient demand estimates from grocery scanner data on single-person households.
3. **The Key Empirical Fact:**
   - *Prompt:* What does the consumer population actually look like in plain English?
   - *Example Beat:* I find that while the average consumer is reluctant to switch products, there is substantial preference dispersion: over one-third of consumers actively enjoy product switching.
4. **The Economic Punchline & Welfare Takeaway:**
   - *Prompt:* What surprising economic effect happens when the firm can identify these types?
   - *Example Beat:* Evaluating counterfactual pricing policies reveals that dynamic price discrimination is not universally extractive: to attract consumers currently buying outside goods, the firm must offer steep introductory discounts to overcome switching reluctance, expanding consumer surplus by nearly 7\% and increasing overall market welfare.

---

## 3. Introduction Diagnostic & Feedback Rubric

### Current Draft Diagnosis (`mason_draft.tex`, lines 94–105)
* **The Casual Opening:** The current text opens with *"The decision of what to buy at the grocery store, what TV show to watch, or what to order at a restaurant..."*  
  *Critique:* This feels like an undergraduate essay hook. A smart economist wants to know the economic stakes immediately.
* **Missing Narrative Arcs:**
  - The trade-off between *customer poaching* (investing in new buyers) and *customer harvesting* (milking existing buyers) is never set up.
  - The reader is told that price discrimination is studied, but not *why* knowing switching preferences changes the firm's pricing incentives relative to simply looking at past purchases.
  - The welfare finding is stated abruptly without explaining the economic mechanism (introductory discounts expanding market participation).

### The 5-Paragraph IO Introduction Architecture

#### Paragraph 1: The Economic Motivation & Dynamic Trade-Off
* **Goal:** Establish that in repeated purchase settings, demand is dynamic—past choices change current willingness to pay.
* **Key Idea for the Author:** Frame the firm's classic tension. When a firm sets prices over time, it faces a fundamental trade-off: should it set a low price today to "invest" in building a customer base for tomorrow, or should it set a high price today to "harvest" the willingness to pay of customers who are already attached?
* **Why it matters to a naive economist:** They immediately recognize the dynamic programming problem (Bellman equation, investment vs. harvesting) without needing specific category details yet.

#### Paragraph 2: The Information Problem (History vs. Intrinsic Type)
* **Goal:** Explain why tracking purchase history alone leaves the firm with an informational blind spot.
* **Key Idea for the Author:** Modern firms track past purchases ($h_0$). But past purchase is an imperfect signal. A consumer who bought yesterday might have bought because they are a creature of habit who hates switching (easy to harvest tomorrow), or because they are a variety rotator who bought on a whim and will rotate away tomorrow unless heavily discounted. Conditioning prices on history alone forces the firm to price to an average mixture. Price discriminating on *switching type* allows the firm to untangle this friction.

#### Paragraph 3: Research Design & Setting
* **Goal:** Introduce the two-period theoretical model and the empirical scanner dataset.
* **Key Idea for the Author:**
  - Explain *why yogurt*: it is a high-frequency, non-durable consumer good with limited storability (avoiding durable inventory/stockpiling confounds) and a rich variety of flavors.
  - Explain *why single-person households*: cleanly isolates individual switching preferences from intra-household compromises (e.g., parents buying different flavors for children).
  - Highlight the *continuous basket novelty metric*: in grocery data, people often buy baskets of multiple items. Explain that your metric captures switching intensity continuously based on basket shares, rather than forcing an artificial binary choice.

#### Paragraph 4: Empirical Findings & Pricing Mechanisms
* **Goal:** Summarize the empirical distribution of switching tastes and how it drives dynamic prices.
* **Key Idea for the Author:**
  - Average consumer is switching-averse (inertia), but there is wide heterogeneity (over a third prefer switching).
  - Walk the reader through how the firm prices to these types: for consumers currently outside the product, the firm must offer substantial introductory price cuts to overcome switching aversion; once inside, the firm can charge higher retention prices.

#### Paragraph 5: The Welfare Punchline & Paper Roadmap
* **Goal:** Deliver the counter-intuitive welfare result and outline the paper.
* **Key Idea for the Author:**
  - Antitrust and public debates often assume personalized dynamic pricing always harms consumers by extracting surplus.
  - Show the counter-result: for prospective buyers outside the firm, revealing switching preferences compels the firm to offer deep introductory price cuts, expanding consumer surplus (+6.95%) and increasing total welfare (+4.75%) by mitigating the monopoly output restriction.
  - Conclude with the standard roadmap paragraph ("Section 2 reviews the literature...").

---

## 4. Literature & Contribution Rubric

Positioning should not be a chronological reading list; it must establish the **frontier**, the **gap**, and **how this paper fills it**.

| Literature Strand | What Existing Papers Do | Where They Stop (The Gap) | What Your Paper Does |
| :--- | :--- | :--- | :--- |
| **1. Behavior-Based Price Discrimination (BBPD)** *(Klemperer 1987, Fudenberg & Tirole 2000, Chen 1997)* | Model firms conditioning prices on whether a consumer previously bought ($h_0 \in \{0, j\}$). | Assume consumers have **homogeneous switching costs**; purely theoretical models with stylized 2-type setups. | Introduces **continuous, empirical heterogeneity in switching tastes ($\gamma_i$)** interacting with history. |
| **2. Empirical Variety-Seeking & Product Switching** *(Lattin 1987, Chintagunta 1999, Dubé 2004)* | Estimate brand switching, novelty, and variety rotation in consumer packaged goods. | Strictly **demand-side econometrics**. Treat retail prices as exogenous; never solve the firm's dynamic pricing problem. | Embeds estimated switching preference distributions directly into a **dynamic profit-maximization solver**. |
| **3. Personalized Pricing & Profiling** *(Bergemann et al. 2015, Dubé & Misra 2023)* | Analyze welfare when firms target consumers based on data profiles. | Focus on **static price elasticity ($\alpha_i$)** or static brand preference ($\beta_i$), ignoring dynamic state dependence. | Evaluates the specific economic value of **dynamic switching information** where current purchases shift future elasticity. |
| **4. Empirical State Dependence in CPG** *(Heckman 1981, Keane 1997, Dubé, Hitsch & Rossi 2010)* | Distinguish true state dependence from unobserved heterogeneity in panels. | Focus on brand inertia/loyalty in single-choice settings; do not run dynamic supply counterfactuals. | Formulates **continuous multi-product basket switching** and links estimates to optimal dynamic price paths. |

---

## 5. Theoretical Model & Intuition Diagnostic

### The Relative Utility Differencing ($q(h)$)
In lines 152–160 of `mason_draft.tex`, the indicator $q(h)$ appears abruptly.  
*Intuition to make explicit:*
* Utility from the outside option is normalized to 0 (plus shock $\varepsilon_{0t}$).
* A consumer compares buying good $j$ against taking the outside option $0$:
  - If they bought the outside option last week ($h_{t-1} = 0$): Buying $j$ today represents a switch ($0 \to j$). They earn switching utility $+\gamma$. Buying the outside option again is staying put ($0 \to 0$), earning 0 switching utility. The net switching advantage of good $j$ is **$+\gamma$** ($q(0) = +1$).
  - If they bought good $j$ last week ($h_{t-1} = j$): Buying $j$ today is staying put ($j \to j$), earning 0 switching utility. Switching to the outside option ($j \to 0$) yields switching utility $+\gamma$. Therefore, relative to the outside option, choosing $j$ forfeits the switching utility, creating a net relative switching term of **$-\gamma$** ($q(j) = -1$).
* *The Takeaway:* Higher $\gamma$ makes outside consumers more eager to buy $j$, but makes inside consumers more eager to leave $j$.

### The First-Period Pricing Equation: Investment vs. Harvesting
In line 225, equation (10) states:
$$p_1^*(h_0) = c - \frac{1}{\alpha(1-s_1^*(h_0))} - \Delta \pi_2$$
A naive economist needs this equation dissected:
1. $c$: Marginal cost.
2. $-\frac{1}{\alpha(1-s_1^*)}$: The **static monopoly markup** on a logit demand curve (since $\alpha < 0$, this term is positive).
3. $-\Delta \pi_2 = -(\pi_2(j) - \pi_2(0))$: The **dynamic opportunity cost of a sale**.
   - **The Investment Incentive ($\Delta \pi_2 > 0$):** If a customer is more profitable tomorrow when they hold product $j$ today ($\pi_2(j) > \pi_2(0)$), then $-\Delta \pi_2 < 0$. The firm discounts today's price below the static monopoly price to "invest" in customer acquisition.
   - **The Harvesting Incentive ($\Delta \pi_2 < 0$):** If a customer is less profitable tomorrow when held today (e.g., a variety-seeker who will suffer fatigue and demand lower prices tomorrow), $-\Delta \pi_2 > 0$. The firm adds an extra markup today to "harvest" the consumer before they leave.

### Comparative Statics Intuition: Why Derivative Signs Flip
In equations (12) and (13) (lines 245–250):
* **Period 2 Derivative:** $\frac{dp_2^*(h_1)}{d\gamma} = -\frac{q(h_1)s_2^*(h_1)}{\alpha}$ (remember $-\frac{1}{\alpha} > 0$):
  - After an outside purchase ($h_1 = 0 \implies q = +1$): $\frac{dp_2^*(0)}{d\gamma} > 0$. Higher $\gamma$ raises the consumer's willingness to switch into $j$. The firm exploits this by charging a higher price.
  - After an inside purchase ($h_1 = j \implies q = -1$): $\frac{dp_2^*(j)}{d\gamma} < 0$. Higher $\gamma$ means the consumer is bored of $j$ and wants to switch out. To prevent them from leaving, the firm must lower its price.
* **Period 1 Ambiguity for Inside Consumers ($h_0 = j$):**
  - Direct effect: higher $\gamma$ lowers immediate willingness to repeat buy (pushes price down).
  - Dynamic effect: higher $\gamma$ reduces future retention value $\Delta \pi_2$, removing the incentive to subsidize period 1 (pushes price up).
  - The two economic forces oppose each other, yielding an ambiguous net derivative.

### Missing Elements to Fix in the Theory Section
- **Insert Missing Table:** At line 374, `\input{assets/current/gamma-uncertainty.tex}` is missing. It reports the value of information under different priors (Equal, Habit-skewed, Novelty-skewed).
- **Add Caption to Figure 6:** Line 390 has `\begin{figure}` without a `\caption{...}`.

---

## 6. Data & Demand Model Rubric

### Explaining Institutional Details to an Economist
* **Why Single-Person Households?** In multi-person households, seeing blueberry and plain yogurt in the same weekly basket could mean one person loves variety, or it could mean person A only eats blueberry and person B only eats plain. Subsetting to single-person households guarantees that basket variation reflects individual preferences.
* **Why Weekly Aggregation?** Yogurt is perishable. Unlike canned goods or laundry detergent, consumers rarely buy large inventories to stockpile for future months. Weekly purchases align closely with weekly consumption cycles.

### The Continuous Basket-Share Novelty Metric
* *Equation:* $N_{ijt} = 1 - w_{ij,t-1}$, where $w_{ij,t-1}$ is the share of flavor $j$ in last week's yogurt basket.
* *Pedagogical Walkthrough:* Explain that if a consumer bought 3 berry yogurts and 1 plain yogurt last week ($Q = 4$):
  - Choosing berry this week has switching intensity $1 - 3/4 = 0.25$ (mostly repeat consumption).
  - Choosing plain this week has switching intensity $1 - 1/4 = 0.75$ (mostly a switch).
  - Choosing other has switching intensity $1 - 0/4 = 1.00$ (a complete switch).
* This provides a continuous measure in $[0, 1]$ that naturally accommodates multi-item grocery shopping.

### The Econometric Identification Argument (Heckman 1981)
A smart economist referee will immediately ask: *"How do you know $\gamma_i$ is true state-dependent switching preference, rather than just an unobserved persistent taste for plain yogurt?"*
* **The Diagnostic Explanation to Include:**
  - *Spurious state dependence:* A consumer who persistently buys Plain yogurt could simply have a high intrinsic brand taste $\beta_{i,\mathrm{plain}}$.
  - *True state dependence ($\gamma_i$):* Is identified by **within-household basket transitions over time**. Holding shelf prices constant, does a household's probability of buying Plain in week $t$ drop significantly when Plain was heavily consumed in week $t-1$ versus when it was absent?
  - Random coefficients on flavor constants ($\beta_j$) absorb long-run household baseline tastes, while $\gamma_i$ isolates the causal shift in choice probability driven by last week's basket share.

---

## 7. Results & Counterfactual Welfare Rubric

### Explaining the Empirical Estimates (`assets/pricing_comparison/demand-estimates.tex`)
* Mean switching taste $\mu_\gamma = -0.84$, standard deviation $\sigma_\gamma = 2.10$.
* *The Economic Interpretation:* The average consumer exhibits switching aversion (negative mean), requiring an implied median subsidy of $\$0.52$ per shopping occasion to switch away from their focal product.
* *The Heterogeneity Insight:* Because $\sigma_\gamma = 2.10$ is large relative to $|\mu_\gamma|$, the normal distribution implies $\Phi(-(-0.84)/2.10) = 1 - \Phi(0.40) \approx 34.5\%$ of consumers have $\gamma_i > 0$. Over one-third of the market actively derives positive utility from switching.

### Insert the Missing Aggregate Welfare Table
In Section 11, line 635, insert the summary table:
```latex
\input{assets/pricing_comparison/plain-averages.tex}
```
This table contains the central empirical punchline of the paper:
* **Outside Consumers:** Consumer Surplus **+6.95%**, Revenue **+2.96%**, Total Welfare **+4.75%**.
* **Inside Consumers:** Consumer Surplus **-2.75%**, Revenue **+2.01%**, Total Welfare **-0.33%**.

### Deconstructing the Welfare Paradox (Why Price Discrimination Expands Welfare)
A naive economist expects third-degree price discrimination by a monopolist to reduce consumer surplus and deadweight loss. Why does it increase surplus and welfare here?
1. **The Pooling Distortion under Uniform Pricing:** Under a uniform price, the firm cannot distinguish between an outside consumer who is deeply attached to other products and an outside consumer who is ready to switch. The uniform price is set too high for the attached non-buyers, inefficiently excluding them from the market.
2. **The Introductory Discount under Informed Pricing:** When the firm learns switching types, it recognizes that attached outside consumers ($\gamma < 0$) face a high psychological barrier to switch to Plain yogurt. To overcome this inertia, the firm offers a **steep introductory price reduction in period 1**.
3. **Market Expansion & Allocative Efficiency:** This introductory discount brings consumers into the market who would have otherwise inefficiently chosen the outside option under monopoly pricing. The increase in period 1 consumption generates substantial consumer surplus (+6.95%) and increases total welfare (+4.75%), dominating the subsequent period 2 price rise.
4. **Inside Consumers Face Extraction:** For consumers already inside the market, the firm uses type information to harvest attached consumers with higher prices in both periods, reducing consumer surplus (-2.75%).

---

## 8. Conclusion Rubric

To give the conclusion "touch" rather than just restating numbers:
1. **Reframe the Big Picture:** Dynamic pricing is not just about tracking where consumers have been; it is about anticipating how their willingness to pay evolves based on their underlying desire for product change.
2. **Policy Implications (Antitrust & Privacy):** Regulatory bodies (e.g., FTC, EU regulators) often view behavior-based personalized pricing with skepticism, proposing bans on consumer tracking. Your paper provides a nuanced counter-argument: in markets with switching inertia, banning dynamic profiling would eliminate introductory discount incentives, hurting prospective outside consumers who benefit most from price cuts.
3. **Managerial Implications:** Supermarkets and retail platforms using loyalty card data should tailor introductory promotional discounts to consumers exhibiting high inertia in outside categories, while using loyalty rewards rather than price cuts to retain attached buyers.
4. **Limitations & Frontiers:** Note that this is a monopoly pricing benchmark; in an oligopoly setting with competing national brands, poaching incentives might intensify price competition even further.

---

## 9. Appendix Expansion: Recommended Derivations, Tables & Figures

### Derivations to Add or Restore in the Appendix

#### 1. Non-Negativity Kuhn-Tucker Conditions ($p_t \ge 0$)
* *Why it's needed:* Optimal unconstrained prices in period 1 can be negative (the firm wants to pay consumers to adopt). In practice, prices must be non-negative ($p_t \ge 0$).
* *Derivation to include:*
  - Write the Lagrangian: $\mathcal{L}(p_1, \lambda_1) = \Pi(p_1; h_0) + \lambda_1 p_1$.
  - State the Kuhn-Tucker conditions: $\frac{\partial \Pi}{\partial p_1} + \lambda_1 = 0$, $\lambda_1 \ge 0$, $\lambda_1 p_1 = 0$.
  - Derive the exact cutoff $\gamma_{\mathrm{bound}}(h_0)$ where the constraint binds:
    $$\left. \frac{\partial \Pi}{\partial p_1} \right|_{p_1 = 0} \le 0 \iff c - \frac{1}{\alpha(1 - s_1(0, h_0))} - \Delta \pi_2 \le 0$$
  - Show how comparative statics evaluate on the boundary ($dp_1^*/d\gamma = 0$ when $p_1^* = 0$).

#### 2. Dynamic Consumer Surplus (Two-Period Inclusive Value in Dollars)
* *Why it's needed:* Figures 7 and 9 plot consumer surplus changes, but the mathematical formula is never defined in the text.
* *Derivation to include:*
  - Using Small & Rosen (1981), define per-period inclusive value:
    $$\mathrm{IV}_t(h_{t-1}, p_t) = \log\left( 1 + \exp\left( \beta + \alpha p_t + q(h_{t-1})\gamma \right) \right)$$
  - Write ex-ante expected two-period consumer surplus in dollars (dividing by marginal utility of income $|\alpha|$):
    $$CS(h_0) = \frac{1}{|\alpha|} \left[ \mathrm{IV}_1(h_0, p_1^*) + s_1^*(h_0) \mathrm{IV}_2(j, p_2^*(j)) + (1 - s_1^*(h_0)) \mathrm{IV}_2(0, p_2^*(0)) \right]$$
  - State the percentage change formula relative to Uniform:
    $$\Delta CS\% = 100 \times \frac{CS_{\mathrm{Informed}} - CS_{\mathrm{Uniform}}}{|CS_{\mathrm{Uniform}}|}$$

#### 3. Joint Profit Concavity & Second-Order Conditions (SOC)
* *Why it's needed:* Proves that the stationary points found by backward induction are unique global maxima.
* *Derivation to include:*
  - Show that because period 2 prices depend only on state $h_1 \in \{j, 0\}$, the cross-partial derivatives $\frac{\partial^2 \Pi}{\partial p_1 \partial p_2(a)} = 0$.
  - Prove that the Hessian matrix of the two-period profit function is negative definite everywhere, ensuring global concavity.

#### 4. Mixture Demand FOCs under Uncertainty (Uniform Benchmark)
* *Why it's needed:* Explains how the solver computes uniform prices when the firm only knows the distribution of types.
* *Derivation to include:*
  - Mixture demand: $A(p, h; \bm{\mu}) = \sum_r \mu_r s_r(p, h)$.
  - Show why mixture demand violates the simple single-product logit markup formula:
    $$p_1^*(h; \bm{\mu}) = c - \Delta W(\bm{\mu}) - \frac{\sum_r \mu_r s_{1,r}}{\alpha \sum_r \mu_r s_{1,r}(1 - s_{1,r})}$$
  - Note the computational algorithm used to ensure convergence to the global optimum.

#### 5. Simulated Maximum Likelihood (SML) Derivations (Restore Lines 918–1048)
* *Action:* Uncomment and clean up the existing commented text in `mason_draft.tex`.
* *Key formulas to display:*
  - **Log-Sum-Exp Trick:** To prevent floating-point underflow when evaluating $\log \hat{L}_i(\theta)$:
    $$\log \widehat{L}_i(\theta) = m_i + \log\left( \sum_{r=1}^R \exp(\ell_{ir} - m_i) \right) - \log R, \quad \text{where } m_i = \max_r \ell_{ir}$$
  - **Analytical Simulated Score:** The gradient vector $\nabla_\theta Q_R(\theta) = -\sum_i \sum_r w_{ir}(\theta) \nabla_\theta \ell_{ir}(\theta)$ with posterior weights $w_{ir}$.
  - **Asymptotic Covariance Matrix:** The robust sandwich estimator $\widehat{\operatorname{Var}}(\hat{\theta}) = \mathbf{H}^{-1} \mathbf{G} \mathbf{H}^{-1}$.

### Recommended Figures & Tables for the Appendix

1. **Table: Value of Information across Priors (`assets/current/gamma-uncertainty.tex`)**  
   - Shows the profit gain from knowing types across Equal, Habit-skewed, and Novelty-skewed priors. Confirms that information is 4 to 5 times more valuable when facing outside consumers ($\Delta \Pi \approx \$0.26$) than inside consumers ($\Delta \Pi \approx \$0.05$).
2. **Figure: Joint Heterogeneity Distribution (`assets/raw-heterogeneity.pdf`)**  
   - 2D contour plot showing the joint distribution of price sensitivity $\alpha_i$ and switching preference $\gamma_i$, visually demonstrating that variety-seekers exist across all income and price-sensitivity levels.
3. **Table: First-Stage Price Endogeneity Regressions (`assets/results/demand_controlled/first_stage.tex`)**  
   - Reports the Hausman-style instrument (outside DMA price) first stage, proving instrument relevance ($F > 10$).
4. **Table: Dynamic State-Dependent Elasticity Matrix**  
   - A $3 \times 3$ elasticity matrix showing how price elasticities for Plain, Berry, and Other change depending on what was purchased in week $t-1$.
5. **Figure: Flavor Robustness (Berry vs. Plain Offers and Welfare)**  
   - Includes `assets/current/separate-berry.png` and `separate-plain.png` to demonstrate that the welfare findings replicate when pricing Berry yogurt.

---

## 10. Technical & Typo Checklist for `mason_draft.tex`

| Line | Location | Current Text | Recommended Correction | Reason |
| :--- | :--- | :--- | :--- | :--- |
| **85** | Abstract | `INSERT ABSTRACT` | Replace with formal 4-part abstract | Abstract is missing |
| **103** | Intro | `"initiall outside consumer"` | `"initially outside consumer"` | Typo |
| **135** | Theory | `"who produes a single good"` | `"who produces a single good"` | Typo |
| **137** | Theory | `"price discrminate"` | `"price discriminate"` | Typo |
| **148** | Demand | `"homeogeneous price sensitivity"` | `"homogeneous price sensitivity"` | Typo |
| **164–167** | Demand | Broken empty math align block | Consolidate share definition on one line | Formatting bug |
| **255** | Comp. Statics | `"Profit's respons to $\gamma$"` | `"Profit's response to $\gamma$"` | Typo |
| **262** | Comp. Statics | `"at a give price"` | `"at a given price"` | Typo |
| **374** | Uncertainty | Text references table comparing objectives | Insert `\input{assets/current/gamma-uncertainty.tex}` | Table was omitted |
| **390** | Uncertainty | `\begin{figure}` has no caption | Add `\caption{Welfare changes by quintile...}` | Caption is missing |
| **394** | Uncertainty | `"the firming able to capitalize"` | `"the firm being able to capitalize"` | Typo |
| **429** | Data | `"three disticnt categories"` | `"three distinct categories"` | Typo |
| **444** | Data | `"natural occurence"` | `"natural occurrence"` | Typo |
| **521** | Estimation | `$y_{i0t} = \max\{7-Q_{it}, 0\}$` | Align with weekly binary outside specification | Model consistency |
| **635** | Counterfactual | Discusses aggregate welfare levels | Insert `\input{assets/pricing_comparison/plain-averages.tex}` | Summary table missing |
| **914–1125** | Appendix | Derivations and results commented out | Uncomment and organize into formal subsections | Restores missing math |
