# Contribution & Literature Positioning Guide

**Project Title**: *Optimal Pricing with Preferences for Product Switching*  
**Author**: Tate Mason  

This guide provides a comprehensive reference on the paper's novel contributions, how it bridges four adjacent literatures, how to defend its originality against referee and committee questions, and ready-to-use text for the draft.

---

## 1. Executive Summary: The Core Elevator Pitch

### The One-Sentence Pitch
> *This paper is the first to quantify the market and welfare consequences of price-discriminating on consumers' intrinsic switching preferences ($\gamma_i$), bridging empirical random-coefficient demand estimates from grocery scanner data with dynamic monopoly pricing theory.*

### The One-Paragraph Pitch
> While the dynamic pricing literature has long examined behavior-based price discrimination conditioned on past purchase histories, it almost universally assumes consumers have homogeneous switching costs. Conversely, the empirical marketing and industrial organization literatures have documented rich consumer heterogeneity in variety-seeking and brand loyalty, but treat retail pricing as exogenous. This paper bridges that divide. I construct a continuous basket-share novelty metric from multi-product scanner data, estimate the joint population distribution of switching preferences and price sensitivities using simulated maximum likelihood, and embed these estimates into a dynamic pricing model. Comparing a uniform policy against a quintile-informed counterfactual reveals that type-based price discrimination is not a pure surplus-extraction mechanism: for prospective buyers outside the product, revealing variety-seeking types compels the firm to offer deep introductory price cuts, increasing both consumer surplus (+6.95%) and total welfare (+4.75%).

---

## 2. Positioning Against Four Neighboring Literatures

```
+------------------------------------+      +------------------------------------+
| 1. Dynamic / Behavior-Based Pricing|      | 2. Variety-Seeking Demand Modeling |
|   (Fudenberg & Tirole, Chen 1997)  |      |   (Lattin 1987, Chintagunta 1999)  |
|                                    |      |                                    |
| • Price off history (buy / no-buy) |      | • Estimate novelty/variety demand  |
| • Assume homogeneous switching cost|      | • Strictly demand-side (no supply) |
| • No empirical scanner estimation  |      | • Prices treated as exogenous      |
+-----------------+------------------+      +-----------------+------------------+
                  \                                  /
                   \                                /
                    \                              /
                     +----------------------------+
                     |        YOUR PAPER          |
                     |                            |
                     | • Heterogeneous gamma_i    |
                     | • Estimated on scanner data|
                     | • Solves optimal pricing   |
                     | • Quantifies value of type |
                     |   information & welfare    |
                     +-------------+--------------+
                                   |
                                   |
                     +-------------+--------------+
                     | 3. Personalized Pricing &  |
                     |    Targeting Literature    |
                     |    (Dubé & Misra 2023)     |
                     |                            |
                     | • Personalize off static   |
                     |   price elasticity (alpha) |
                     | • Ignores dynamic switching|
                     +----------------------------+
```

---

### Literature 1: Behavior-Based Price Discrimination (BBPD)
* **Key Papers**: Klemperer (1987), Chen (1997), Fudenberg & Tirole (2000), Villas-Boas (1999, 2004), Esteves (2010), Choe et al. (2018).
* **What they do**: Study firms conditioning dynamic prices on purchase history ($h_0 \in \{0, j\}$), focusing on customer poaching or harvesting locked-in consumers.
* **Where they stop**:
  1. Consumers are assumed to be **homogeneous in switching costs**, or switching is modeled as an exogenous scalar cost $s$.
  2. Models are almost strictly **pure theoretical benchmarks** without empirical estimation or realistic multi-product choice environments.
* **Your contribution**: You introduce **continuous, persistent heterogeneity in switching tastes ($\gamma_i$)**, showing that optimal price paths depend fundamentally on the *interaction* between purchase history $h_0$ and switching type $\gamma_i$. Furthermore, you calibrate the supply model using real micro-estimates.

---

### Literature 2: Variety-Seeking & Novelty Demand Estimation
* **Key Papers**: McAlister (1982), Givon (1984), Lattin & McAlister (1985), Lattin (1987), Kahn (1995), Chintagunta (1999).
* **What they do**: Demonstrate that consumers in consumer packaged goods (CPG) markets value variety and flavor rotation; estimate brand switching and novelty parameters.
* **Where they stop**:
  1. They are **strictly demand-side empirical studies**.
  2. They treat observed shelf prices as exogenous or given by retail data and **never solve the firm's dynamic profit-maximization problem**.
* **Your contribution**: You take the estimated distribution of novelty preferences and feed it into a dynamic pricing solver to evaluate how a firm should optimally price when it can observe or infer those types.

---

### Literature 3: Personalized Pricing with Consumer Data
* **Key Papers**: Bergemann, Brooks, & Morris (2015), Dubé & Misra (2023), Kehoe et al. (2023).
* **What they do**: Quantify revenue and welfare effects when firms use machine learning or demographic profiles to personalize prices.
* **Where they stop**:
  1. They focus on **static price discrimination**: firms target consumers based on **price sensitivity ($\alpha_i$)** or **brand willingness-to-pay ($\beta_i$)**.
  2. They abstract entirely from **dynamic state dependence** (how past choices causally alter future elasticities).
* **Your contribution**: You isolate the specific economic value of **dynamic type information** (revealing switching quintiles $\gamma_i$) over and above observing purchase history alone, showing how dynamic state dependence alters the standard surplus-extraction mechanism.

---

### Literature 4: Empirical State Dependence in CPG
* **Key Papers**: Heckman (1981), Erdem & Keane (1996), Keane (1997), Dubé, Hitsch, & Rossi (2010).
* **What they do**: Rigorously separate true state dependence from unobserved persistent heterogeneity in household scanner data.
* **Where they stop**:
  1. They focus primarily on **brand loyalty, inertia, or habit formation** (positive state dependence) rather than **variety seeking / novelty rotation**.
  2. They stop at econometric estimation and do not evaluate counterfactual dynamic pricing policies.
* **Your contribution**: You formulate novelty over continuous multi-product baskets ($N_{ijt} = 1 - w_{ij,t-1}$) and directly connect the estimated heterogeneity distribution to dynamic firm strategy.

---

## 3. The Three Concrete Pillars of Your Contribution

| Pillar | Methodological Innovation | Substantive Economic Finding |
| :--- | :--- | :--- |
| **1. Dynamic Theory** | Two-period monopoly model with continuous switching types ($\gamma$), initial history ($h_0$), non-negativity constraint ($p_t \ge 0$), and closed-form continuation value derivatives ($\frac{d\Pi^*}{d\gamma}$). | Identifies the asymmetric tension between "investing" (Period 1 discounts for outside variety-seekers) and "harvesting" (Period 2 markups on inside habit-formers). |
| **2. Empirical Demand** | Continuous multi-flavor basket novelty metric ($N_{ijt} = 1 - w_{ij,t-1}$) estimated via SML with 128 antithetic draws across 15,752 single-person households. | Finds modest average habit ($\mu_\gamma = -0.84$) but wide heterogeneity ($\sigma_\gamma = 2.10$), demonstrating that strong habit-formers and active variety-seekers coexist in the market. |
| **3. Policy Counterfactual** | Contrasts a Uniform baseline (known population distribution $G(\gamma)$ and history $h_0$) against an Informed counterfactual (revealing switching quintiles). | **Key Result**: Informed pricing is not universally extractive. For initial non-buyers, it yields **+6.95% Consumer Surplus** and **+4.75% Total Welfare** through aggressive introductory price reductions. |

---

## 4. Committee & Referee Defense Guide

When discussing your contributions during seminars, exams, or referee responses, anticipate the following questions:

### Question 1: *"Hasn't Dubé, Hitsch, and Rossi (2010) already estimated state dependence in CPG?"*
* **Defense**: *"Yes, Dubé, Hitsch, and Rossi (2010) is the benchmark paper for proving that state dependence exists after controlling for heterogeneity. However, their paper is exclusively a demand-side econometrics paper focused on brand inertia. My paper does two things differently: first, I model multi-flavor variety-seeking and novelty rotation rather than single-product inertia; second, I take the estimated distribution and solve the firm's dynamic pricing problem under different information structures, which they do not do."*

### Question 2: *"Isn't this just behavior-based price discrimination (BBPD) like Fudenberg & Tirole (2000)?"*
* **Defense**: *"Standard BBPD models allow the firm to condition prices strictly on whether a consumer bought in the past ($h_0$). In those models, all consumers share the same switching cost. In my setting, consumers have heterogeneous intrinsic switching preferences ($\gamma_i$). I evaluate the marginal value of revealing that preference type to a firm that already observes purchase history, showing that type information interacts dynamically with history."*

### Question 3: *"Why doesn't static personalized pricing (e.g., Dubé & Misra 2023) capture this?"*
* **Defense**: *"Static personalized pricing targets consumers based on their fixed willingness to pay ($\beta_i$) or price elasticity ($\alpha_i$). In a dynamic market, a consumer's price sensitivity in Period 2 is an endogenous function of what they purchased in Period 1 and their switching taste ($\gamma_i$). Static models miss the firm's dynamic investment incentive—specifically, cutting Period 1 prices to capture variety-seeking non-buyers."*

---

## 5. Ready-to-Use LaTeX Text for Your Draft

### For Section 1: Introduction
```latex
I examine the value of information on consumer switching types by solving a two-period 
theoretical model of optimal dynamic pricing and linking it to empirical demand estimates. 
Using Nielsen HomeScan and MarketScan data on single-person households, I estimate a random-coefficient 
discrete-choice demand model that captures flavor-switching preferences while controlling for 
unobserved consumer heterogeneity and price sensitivity. I then use the recovered preference 
distribution to evaluate counterfactual firm pricing under alternative information regimes. 
I find that consumers exhibit modest habit persistence on average, but with substantial heterogeneity. 
Crucially, I find that price discrimination on dynamic types is not unilaterally harmful to consumers: 
for initially outside consumers, informed pricing compels the firm to offer substantial introductory 
price reductions to variety-seekers, expanding total welfare by 4.75\% and consumer surplus by 6.95\%.
```

### For Section 2: Related Literature and Contribution
```latex
\section{Related Literature and Contribution}
\label{sec:literature}

This paper connects and contributes to three primary strands of literature: dynamic price discrimination, the empirical estimation of variety-seeking preferences, and the welfare consequences of consumer profiling.

First, I contribute to the literature on \textbf{dynamic and behavior-based price discrimination} \citep{klemperer1987markets, chen1997paying, fudenberg2000behavior, dube2022personalized}. While standard models study firms conditioning prices on past purchase histories under homogeneous preferences or known switching costs, I extend this framework to allow consumers to possess persistent, heterogeneous intrinsic preferences for switching ($\gamma_i$). I solve the firm's dynamic problem when it possesses varying degrees of information regarding these types, contrasting a uniform benchmark against a quintile-informed counterfactual.

Second, I contribute to the empirical literature on \textbf{state dependence and love of variety} \citep{lattin1987model, chintagunta1999variety, keane1997modeling, dube2010state}. Following \citet{heckman1981heterogeneity}, a central challenge in dynamic demand estimation is separating true state dependence from unobserved persistent heterogeneity. Using high-frequency household scanner panel data, I estimate a mixed logit demand model with flexible random coefficients on both switching preferences and price sensitivities. My novelty measure accommodates multi-product baskets, allowing switching intensity to be defined continuously rather than as a discrete switch.

Third, I contribute to the debate on the \textbf{welfare effects of personalized pricing and consumer data} \citep{bergemann2011targeting, dube2023personalized}. A common concern is that price discrimination unilaterally harms consumers by enabling monopolistic surplus extraction. I show that when consumers exhibit dynamic switching preferences, this intuition does not hold universally: for initially outside consumers, informed pricing induces the firm to offer substantial introductory discounts to variety-seekers, expanding total welfare by 4.75\% and consumer surplus by 6.95\%.
```
