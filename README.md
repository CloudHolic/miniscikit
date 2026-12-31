# miniscikit

Classical machine learning algorithms written from scratch with NumPy, for learning how they work.

NumPy is the only dependency.

The [Wiki](https://github.com/CloudHolic/miniscikit/wiki) explains how each algorithm works, in English and Korean.

## Installation

Python 3.15 or later is required.

```bash
pip install git+https://github.com/CloudHolic/miniscikit
```

## Example

```python
from minisk.datasets import make_moons
from minisk.ensemble import RandomForestClassifier
from minisk.model_selection import train_test_split

x, y = make_moons(n_samples=500, noise=0.2, random_state=0)
x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=0)

model = RandomForestClassifier(random_state=0).fit(x_train, y_train)
print(model.score(x_test, y_test))
```

## Algorithms

The main packages follow the interface of [scikit-learn](https://scikit-learn.org).

| Package | Algorithms |
|---|---|
| `minisk.linear_model` | Linear Regression, Ridge, Lasso, Elastic Net, Logistic Regression |
| `minisk.svm` | Support Vector Machines |
| `minisk.gaussian_process` | Gaussian Process |
| `minisk.decomposition` | PCA |
| `minisk.manifold` | t-SNE |
| `minisk.cluster` | k-Means, DBSCAN |
| `minisk.mixture` | Gaussian Mixture |
| `minisk.tree` | Decision Tree |
| `minisk.ensemble` | Random Forest, Gradient Boosting, Histogram Gradient Boosting |

### Extra

`minisk.extra` holds algorithms that scikit-learn does not have. Each package follows the interface of the library it is named after.

| Package | Algorithms & Library |
|---|---|
| `minisk.extra.xgboost` | [XGBoost](https://xgboost.readthedocs.io) |
| `minisk.extra.lightgbm` | [LightGBM](https://lightgbm.readthedocs.io) |
| `minisk.extra.catboost` | [CatBoost](https://catboost.ai) |
| `minisk.extra.hmmlearn` | [HMM](https://hmmlearn.readthedocs.io) |
| `minisk.extra.umap` | [UMAP](https://umap-learn.readthedocs.io) |

It also has building blocks to use on their own: `extra.losses` (losses with their derivatives), `extra.tree` (a single tree grown from gradients), and `extra.numeric` (numerically stable functions such as `softmax`).

## License

MIT
