# Machine Learning & Deep Learning – Assignments 1 and 2

Python solutions for two assignments covering exploratory data analysis, regression,
classification, clustering, dimensionality reduction and neural-network word embeddings.

## Project structure

```
.
├── MLDL_Assignment_1.py   # EDA, correlation, PCA, Find-S, KNN
├── MLDL_Assignment_2.py   # LWR, Linear/Polynomial Regression, Decision Tree,
│                          # Naive Bayes, K-Means, Word2Vec
├── README.md
├── find_s_data.csv        # created automatically by Assignment 1 (Q4)
└── outputs/               # plots saved here automatically
```

## Requirements

- Python 3.9 or newer
- Libraries: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

**Internet is needed once** for the following datasets, which are downloaded and cached
the first time they are used:

| Dataset | Used in |
|---|---|
| California Housing | Assignment 1 – Q1, Q2 |
| Boston Housing (OpenML) | Assignment 2 – Q2 Part A |
| Auto MPG (seaborn / UCI / OpenML) | Assignment 2 – Q2 Part B |
| Olivetti Faces | Assignment 2 – Q4 |

Iris and Breast Cancer ship with scikit-learn, so no download is required for them.

## How to run

Run a whole assignment:

```bash
python MLDL_Assignment_1.py
python MLDL_Assignment_2.py
```

Each plot window must be closed before the script continues. Every figure is also saved
as a PNG in the `outputs/` folder.

Run a single question (example):

```bash
python -c "import MLDL_Assignment_1 as a; a.q3_pca()"
python -c "import MLDL_Assignment_2 as a; a.q6_word_embeddings()"
```

On a machine without a display (e.g. a server), run with
`MPLBACKEND=Agg python MLDL_Assignment_1.py` to skip the plot windows and only save the images.

---

## Assignment 1 – Exploratory Data Analysis and ML Fundamentals

| Q | Topic | Function | What it does |
|---|---|---|---|
| 1 | EDA & outlier detection | `q1_eda_outliers()` | Loads California Housing, lists numerical features, plots histograms and box plots, counts outliers with the IQR rule (1.5×IQR), prints observations |
| 2 | Correlation analysis | `q2_correlation()` | Correlation matrix, heatmap, strong positive/negative pairs (\|r\| ≥ 0.5), pair plot of selected features, observations |
| 3 | PCA | `q3_pca()` | Standardises Iris, reduces 4 → 2 features, prints explained variance ratio, 2-D scatter plot |
| 4 | Find-S algorithm | `q4_find_s()` | Creates `find_s_data.csv` (EnjoySport examples) if missing, shows the hypothesis after every example and the final hypothesis |
| 5 | K-Nearest Neighbour | `q5_knn()` | 100 random values in [0, 1]; first 50 train (Class 1 if x ≤ 0.5 else Class 2); classifies the other 50 for K = 1, 2, 3, 4, 5, 20, 30; compares results and plots them |

Notes:
- **Q3:** PCA keeps about 95.8% of the variance with two components (PC1 ≈ 72.96%, PC2 ≈ 22.85%).
- **Q4:** Final hypothesis for the included data is `['Sunny', 'Warm', '?', 'Strong', '?', '?']`.
  To use your own data, replace `find_s_data.csv` (last column = target, values `Yes`/`No`).
- **Q5:** KNN is implemented from scratch for 1-D data. Ties for even K (2, 4) are broken by
  the nearest neighbour. A fixed random seed (42) keeps results reproducible.

## Assignment 2 – Regression, Classification, Clustering and Neural Networks

| Q | Topic | Function | What it does |
|---|---|---|---|
| 1 | Locally Weighted Regression | `q1_lwr()` | LWR from scratch (Gaussian kernel) on a noisy sine dataset; plots fits for tau = 0.05, 0.2, 0.5, 2.0 and prints MSE for each |
| 2A | Linear Regression | `q2a_linear_regression()` | Boston Housing; scaling, 80/20 split, MAE, MSE, RMSE, R², actual-vs-predicted plot |
| 2B | Polynomial Regression | `q2b_polynomial_regression()` | Auto MPG; drops missing values, compares degree 1, 2, 3, metrics and plots |
| 3 | Decision Tree | `q3_decision_tree()` | Breast Cancer; tree plot (max_depth = 4), accuracy, confusion matrix, classification report, prediction for a new sample |
| 4 | Naive Bayes | `q4_naive_bayes()` | Olivetti Faces with `GaussianNB`; accuracy and 10 test faces with actual/predicted labels |
| 5 | K-Means | `q5_kmeans()` | Wisconsin Breast Cancer; scaling, 2 clusters, centroids in original units, PCA visualisation, comparison with diagnosis, accuracy / ARI / silhouette |
| 6 | Word embeddings | `q6_word_embeddings()` | Skip-gram Word2Vec written in NumPy: preprocessing, vocabulary, training, embeddings, cosine-similarity neighbours, PCA plot |

Notes:
- **Q1:** Small tau overfits, large tau underfits (approaches a straight line); tau around
  0.2–0.5 gives the best fit.
- **Q2A:** scikit-learn no longer ships Boston Housing, so it is fetched from OpenML. If the
  download fails the code falls back to California Housing and prints a message.
- **Q2B:** Three data sources are tried in order (seaborn, UCI, OpenML). Rows with missing
  horsepower are dropped.
- **Q3:** The "new sample" is a row of mean feature values; replace `new_sample` in the code
  with your own 30 feature values to classify a real case.
- **Q4:** `var_smoothing=1e-2` is used because the 4096 pixel features are highly correlated.
- **Q5:** K-Means reaches about 90.5% agreement with the true diagnosis (ARI ≈ 0.65,
  silhouette ≈ 0.34).
- **Q6:** Word2Vec is implemented in NumPy (no gensim/TensorFlow required). The corpus is a
  small hand-written set of sentences stored in `CORPUS`; replace it with your own text for
  better embeddings. Results on a tiny corpus are noisy.

## Troubleshooting

- **Dataset download errors:** check your internet connection or proxy; scikit-learn caches
  downloads in `~/scikit_learn_data` so later runs work offline.
- **`fetch_openml` parser warnings:** upgrade scikit-learn (`pip install -U scikit-learn`).
- **Plots do not appear:** set a GUI backend (e.g. `MPLBACKEND=TkAgg`) or use the saved PNGs
  in `outputs/`.
- **Different numbers than shown here:** results that depend on random splits are fixed by
  `random_state=42`; different library versions can still cause small differences.
