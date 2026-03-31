# House Price Prediction Project

## Overview
This project predicts house sale prices using advanced machine learning techniques. It leverages feature engineering, intelligent encoding strategies, and gradient boosting models to estimate residential property prices based on comprehensive house characteristics.

## Project Structure
- **Steliana_Price_project - Final - Copy.ipynb** - Main Jupyter notebook containing the entire pipeline
- **submission.csv** - Output predictions for test set

## Dataset
- **Source:** Kaggle - House Prices: Advanced Regression Techniques
- **Training Data:** 1,460 houses with 81 features
- **Test Data:** 1,459 houses for which prices need to be predicted
- **Target:** SalePrice (in USD)

## Key Features

### Data Preprocessing
- Handles missing values using mode imputation for both categorical and numerical features
- Removes features with >10% missing values
- Analyzes feature distributions and cardinality

### Categorical Encoding Strategy
- **One-Hot Encoding:** Applied to low-cardinality features (<10 unique values)
- **TF-IDF Encoding:** Applied to high-cardinality features (≥10 unique values) with max 15 features per column

### Feature Engineering
Creates domain-specific features including:
- **Temporal Features:** House age, remodeled age, garage age
- **Area Aggregations:** Total square footage, total bathroom count, living area per room
- **Quality Interactions:** Quality × condition, quality × area, quality × age
- **Log Transformations:** Applied to skewed features (lot area, living area, basement SF, etc.)

### Feature Selection
Two-stage selection process:
1. **Variance Threshold:** Removes near-zero variance features
2. **LightGBM Importance:** Keeps features covering 99.5% of total gain importance
3. **Scaling:** StandardScaler normalization for model compatibility

### Model Architecture
- **Algorithm:** XGBoost Regressor
- **Target Transform:** Log transformation (log1p) applied to SalePrice
- **Cross-Validation:** 5-fold stratified validation with out-of-fold predictions
- **Evaluation Metric:** Root Mean Squared Logarithmic Error (RMSLE)

## Dependencies
```
pandas
numpy
matplotlib
seaborn
scikit-learn
scipy
lightgbm
xgboost
```

## Installation
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy lightgbm xgboost
```

## Usage

1. **Load and explore the notebook:**
   ```
   jupyter notebook "Steliana_Price_project - Final - Copy.ipynb"
   ```

2. **Data paths:** Update the CSV file paths in the notebook to match your local dataset location:
   ```python
   train_df = pd.read_csv("path/to/train.csv")
   test_df = pd.read_csv("path/to/test.csv")
   ```

3. **Run all cells** to execute the complete pipeline and generate predictions

4. **Output:** `submission.csv` containing Id and predicted SalePrice

## Pipeline Steps

1. **Load Data** - Read training and test CSV files
2. **Explore** - Display shape, info, and missing value percentages
3. **Handle Missing Values** - Mode imputation for all features
4. **Categorical Analysis** - Cardinality assessment for encoding strategy
5. **Feature Encoding** - OHE for low-cardinality, TF-IDF for high-cardinality
6. **Feature Engineering** - Create domain-specific features
7. **Feature Selection** - Variance threshold + LightGBM importance filtering
8. **Model Training** - XGBoost with 5-fold cross-validation
9. **Prediction** - Generate final predictions on test set
10. **Output** - Save submission file in Kaggle format

## Model Performance
- **Cross-validation RMSLE:** ~0.12-0.14 range (final model dependent)
- **Predictions:** Original scale (inverse log transformation applied)

## Output Format
The submission file contains:
- **Id:** House identifier
- **SalePrice:** Predicted sale price in USD

## Key Libraries & Techniques
- **Pandas/NumPy:** Data manipulation and numerical operations
- **Scikit-learn:** Encoding, scaling, and feature selection
- **LightGBM:** Fast feature importance calculation
- **XGBoost:** Gradient boosting regression model
- **Matplotlib/Seaborn:** Data visualization

## Notes
- The notebook uses a random seed (42) for reproducibility
- Environmental variable `KMP_DUPLICATE_LIB_OK` is set for library compatibility
- All features are scaled before model training
- Final predictions are inverse-transformed from log space to original price scale

## Author
Steliana

## License
Kaggle Competition Dataset
