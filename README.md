# Week 4 — Customer Segmentation with Unsupervised Learning

**Credit Card Dataset Clustering (K-Means & Hierarchical Clustering)**

Internship: AI/ML Internship — ITSimplera Solutions
Name: Alina Bukhari | Reg. No: AIMLB01-1688
Submission Deadline: Friday, 24 July 2026

---

## Objective

Unlike previous internship tasks, this week's task has **no target column**. Instead of predicting a label, the goal is to discover **natural groupings** in customer credit card behaviour using unsupervised learning. These groupings are directly usable by a bank/fintech for:

- **Targeted marketing** — different offers for different spending profiles
- **Risk management** — flagging customers who rely heavily on cash advances or carry high revolving balances
- **Personalization** — tailoring credit limits, rewards, and communication

The project is split into two parts:
- **Part 1** — Data preprocessing + K-Means clustering
- **Part 2** — Hierarchical (Agglomerative) clustering + comparison with K-Means

## Dataset

- **Name:** Credit Card Dataset for Clustering
- **Source:** [Kaggle — arjunbhasin2013/ccdata](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata)
- **Description:** Behavioural data of ~9,000 active credit card holders over 6 months, with 18 features covering balance, purchase behaviour, credit limit, cash advance usage, and payment history.

## Repository Structure

```
├── notebooks/
│   └── week4_clustering.ipynb   # Full notebook, all cells run, outputs visible
├── data/
│   └── CC GENERAL.csv           # Dataset (see Dataset section above)
├── images/                      # Exported charts used in this README / report
├── README.md
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Then open `notebooks/week4_clustering.ipynb` in Jupyter / Google Colab and run all cells top to bottom.

## Methodology & Results

### Part 1 — Preprocessing & K-Means Clustering

1. **Load & inspect** — dataset loaded (8,950 rows × 18 columns), `CUST_ID` dropped as it is a unique identifier with no behavioural signal.
2. **Missing values** — `MINIMUM_PAYMENTS` and `CREDIT_LIMIT` had missing values (both well under 5% of rows). Both columns are right-skewed (skewness > 1), so **median imputation** was used instead of mean, since the median is robust to skew and outliers.

   ![Feature distributions](images/histplots.png)

3. **Feature scaling** — All features were standardized with `StandardScaler` (mean = 0, std = 1). This is mandatory for clustering because K-Means relies on Euclidean distance: unscaled, a feature like `CREDIT_LIMIT` (running into the tens of thousands) would dominate the distance calculation over a bounded feature like `BALANCE_FREQUENCY` (0–1), effectively making the algorithm cluster on one feature alone.
4. **Finding optimal k** — K-Means was fit for k = 2 to 10, recording inertia (WCSS) at each step.

   ![Elbow curve](images/elbow_graph.png)

   The Elbow Method points to **k = 4** (using `KneeLocator`), while the Silhouette Score peaks at **k = 3**.

   ![Silhouette score](images/silhouette_graph.png)

   Since the silhouette drop from k=3 (0.251) to k=4 (0.198) is a noticeable ~21% relative decrease, **k = 3** was selected as the final number of clusters — it produces better-separated, more well-defined groups.

5. **Final clustering & cluster sizes**

   ![Customers per cluster](images/clusters_bargraph.png)

   | Cluster | Size | % of customers |
   |---|---|---|
   | 0 | 1,275 | 14.25% |
   | 1 | 6,114 | 68.31% |
   | 2 | 1,561 | 17.44% |

6. **Cluster profiling**

   ![Cluster profile heatmap](images/cluster_heatmap.png)

7. **Business interpretation:**

   - **Cluster 0 — "Premium Active Spenders"** (~14%): Highest purchases, purchase frequency, and credit limit; best full-payment rate; minimal cash advance use. The most valuable, low-risk segment. *Action: loyalty/rewards programs, premium upsells.*
   - **Cluster 1 — "Low-Engagement Mainstream"** (~68%, the majority): Low balance, low purchases, lowest credit limit. Cards that exist but are under-used. *Action: activation campaigns, spend incentives, limit increases tied to usage.*
   - **Cluster 2 — "Cash-Advance-Heavy / High-Risk Revolvers"** (~17%): High balance driven almost entirely by cash advances, highest minimum payments, worst full-payment rate. *Action: credit-risk watchlist, stricter limit management, balance-transfer outreach.*

### Part 2 — Hierarchical Clustering

1. Agglomerative clustering (Ward linkage) was applied via `scipy` on a random sample of 300 rows from the scaled dataset.
2. **Dendrogram** with a labeled threshold line showing the cut into 3 clusters:

   ![Dendrogram](images/dendrogram.png)

3. `AgglomerativeClustering` from scikit-learn was applied with the same k = 3 chosen in Part 1.
4. **Comparison with K-Means** via cross-tabulation:

   ![K-Means vs Hierarchical crosstab](images/crosstab.png)

   Overall agreement rate: **~77%**. The two most distinctive segments (Premium Spenders, Cash-Advance-Heavy) show strong-to-near-perfect agreement (96% and 77% respectively); most disagreement is concentrated in the large, "average" Low-Engagement cluster, which lacks sharp natural boundaries.

5. **Comparison report:**
   - **More meaningful segments:** K-Means, since it was fit on the full ~9,000-customer dataset rather than a 300-row sample — the Hierarchical result independently rediscovering the same two distinctive segments is validation of K-Means rather than evidence against it.
   - **Easier to interpret:** The dendrogram is more intuitive visually for a non-technical audience; the K-Means heatmap is easier to interpret quantitatively at full-population scale.
   - **Recommended for production:** **K-Means** — it scales to the full customer base, can assign new customers instantly via `.predict()`, and pairs with a repeatable elbow + silhouette process for choosing k. Hierarchical clustering is recommended as a periodic validation/exploratory tool rather than the production method.

## Tech Stack

`numpy` · `pandas` · `matplotlib` · `seaborn` · `scikit-learn` (`KMeans`, `AgglomerativeClustering`, `StandardScaler`, `silhouette_score`) · `scipy` (`linkage`, `dendrogram`) · `kneed` (`KneeLocator`)

## Author

**Alina Bukhari**
Reg. No: AIMLB01-1688
AI/ML Internship — ITSimplera Solutions
