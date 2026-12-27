# Used Car Price Prediction

Predicting the price of a used car from its specifications (manufacturer, model, year, mileage, engine and more) by comparing five regression algorithms: **Linear Regression, Ridge, Lasso, KNN and Random Forest**.

**Best result:** the tuned Random Forest reaches a test **R² of 0.72** on the log price, with an average error of about **4,618** in the original price units (the median car price is 15,681).

![Actual vs predicted log price for the five models](images/actual_vs_predicted.png)

## Results

All models use the same preprocessing and the same 80/20 train/test split, and are tuned with 5-fold cross-validation. The metrics are on the log price, except the last column, which is converted back to the original price.

| Model | CV R² | Train R² | Test R² | Test RMSE | Test MAE | Test MAE (price) |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest** | **0.725** | **0.913** | **0.721** | **0.443** | **0.271** | **4,618** |
| KNN | 0.654 | 0.897 | 0.658 | 0.490 | 0.318 | 5,592 |
| Lasso | 0.497 | 0.543 | 0.447 | 0.624 | 0.425 | 7,353 |
| Ridge | 0.497 | 0.543 | 0.447 | 0.624 | 0.425 | 7,357 |
| Linear Regression | 0.497 | 0.543 | 0.447 | 0.624 | 0.425 | 7,357 |

- **Non-linear models win clearly.** KNN and Random Forest capture patterns that the linear models miss.
- **Regularization does not help here.** The best Ridge and Lasso settings use very small penalties, so both end up almost identical to Linear Regression.
- **Random Forest and KNN overfit.** Their train R² is around 0.90, well above their test R², but they still give the best test scores.

![Train and test metrics for the five models](images/model_comparison.png)

## Dataset

The data is the [Car Price Prediction Challenge](https://www.kaggle.com/datasets/deepcontractor/car-price-prediction-challenge) dataset from Kaggle: 19,237 cars and 18 columns. Both the raw and the cleaned files are included in [`data/`](data/).

| Type | Features used |
|---|---|
| Numerical | Levy, Prod. year, Engine volume, Mileage, Cylinders, Airbags, Turbo |
| Categorical | Manufacturer, Model, Category, Leather interior, Fuel type, Gear box type, Drive wheels, Wheel, Color |

`Turbo` is a new feature extracted from the text in `Engine volume`. `ID` and `Doors` were dropped.

## How It Works

### 1. Cleaning and exploration ([`EDA.ipynb`](EDA.ipynb))

| Step | Rows left |
|---|---:|
| Raw data | 19,237 |
| Remove exact duplicates | 18,924 |
| Drop `ID` and `Doors`, then remove the duplicates they were hiding | 15,725 |
| Keep price from 1,000 to 1,000,000, mileage up to 1,000,000 km, engine volume up to 10 | 14,260 |
| Remove cars with an engine volume of 0 | **14,254** |

- **Text to numbers:** removed `km` from `Mileage` and `Turbo` from `Engine volume`.
- **Hidden missing values:** `-` in `Levy` and 0 km in `Mileage` were changed to missing values.
- **Model names:** converted to lowercase, which reduced the unique names from 1,557 to 1,478.
- **Log price:** the price is strongly skewed (9.56), so the target is `log(1 + Price)`, which has a skewness of -0.43.

![Distribution of the price before and after the log transform](images/price_distribution.png)

Among the numerical features, production year has the strongest correlation with the log price (0.43), followed by mileage (-0.23).

<details>
<summary>Show the correlation heatmap</summary>

![Correlation heatmap of the numerical features](images/correlation_heatmap.png)

</details>

### 2. Preprocessing and modeling ([`Models.ipynb`](Models.ipynb))

| Columns | Preprocessing |
|---|---|
| Numerical | Median imputation with missing-value indicators, then standard scaling |
| Manufacturer, Model | Cross-fitted target encoding, then standard scaling |
| Other categorical | One-hot encoding |

The data is split before preprocessing, and every step runs inside a scikit-learn pipeline, so the encoders, imputer and scaler learn only from training data.

Hyperparameters were chosen with `GridSearchCV`, using R² as the score:

| Model | Values tried | Best |
|---|---|---|
| Linear Regression | None | Default |
| Lasso | `alpha`: 0.0001, 0.001, 0.01, 0.1, 1 | `alpha=0.0001` |
| Ridge | `alpha`: 0.1, 1, 10, 100 | `alpha=0.1` |
| KNN | `n_neighbors`: 3, 5, 10, 15, 20<br>`weights`: uniform, distance | `n_neighbors=15`, `weights='distance'` |
| Random Forest (200 trees) | `min_samples_leaf`: 1, 2, 5<br>`max_features`: 0.3, 0.5 | `min_samples_leaf=1`, `max_features=0.5` |

## Run the Project

```bash
git clone https://github.com/mahaElmorsy/UsedCar-price-prediction.git
cd UsedCar-price-prediction
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows, or `source .venv/bin/activate` on macOS and Linux. Then:

```bash
pip install -r requirements.txt
```

Open the notebooks in VS Code and select the `.venv` kernel. To use Jupyter in the browser instead, run `pip install notebook` and then `jupyter notebook`.

Run `EDA.ipynb` first to create the clean data, then `Models.ipynb`. The clean data is already included, so you can also go straight to `Models.ipynb`.

Developed with Python 3.15.2. The exact library versions are in [`requirements.txt`](requirements.txt).

## Project Structure

```text
UsedCar-price-prediction/
├── data/
│   ├── car_price_prediction.csv   # raw data
│   └── car_price_clean.csv        # clean data, created by EDA.ipynb
├── images/                        # charts used in this README
├── EDA.ipynb                      # cleaning and exploration
├── Models.ipynb                   # preprocessing, training, tuning and comparison
├── requirements.txt               # library versions used
└── README.md
```

## Limitations and Next Steps

- **Cheap cars are harder to predict.** In the actual vs predicted plots, the models often overestimate the lowest prices.
- **Reduce overfitting** by trying a wider Random Forest search, including tree depth.
- **Try gradient boosting** models such as XGBoost or LightGBM.
- **Study feature importance** to see which specifications affect the price most.
