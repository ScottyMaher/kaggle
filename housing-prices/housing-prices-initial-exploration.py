import marimo

__generated_with = "0.18.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import cross_val_score, KFold
    from sklearn.preprocessing import OrdinalEncoder
    from sklearn.metrics import mean_squared_error, r2_score
    return HistGradientBoostingRegressor, KFold, Path, cross_val_score, mo, np, pd


@app.cell
def _(Path):
    # Get the directory where this script is located
    DATA_DIR = Path(__file__).parent
    return (DATA_DIR,)


@app.cell
def _(DATA_DIR, pd):
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    train_df
    return test_df, train_df


@app.cell
def _(np, train_df):
    # Prepare features and target
    X_train = train_df.drop(['SalePrice', 'Id'], axis=1)
    y_train = np.log1p(train_df['SalePrice'])  # Log transform target for better performance

    # Identify categorical and numerical features
    categorical_features = X_train.select_dtypes(include=['object']).columns.tolist()
    numerical_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()

    # Quality/Condition features (ordinal) - use target encoding
    train_ordinal_quality_features = ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 
                                'HeatingQC', 'KitchenQual', 'FireplaceQu', 'GarageQual', 'GarageCond']

    train_ordinal_mapping = {
        'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1, np.nan: 0
    }

    # Other ordinal features
    train_exposure_mapping = {'Gd': 4, 'Av': 3, 'Mn': 2, 'No': 1, np.nan: 0}
    train_bsmtfin_mapping = {'GLQ': 6, 'ALQ': 5, 'BLQ': 4, 'Rec': 3, 'LwQ': 2, 'Unf': 1, np.nan: 0}

    X_train_processed = X_train.copy()

    # Apply ordinal encodings
    for col in train_ordinal_quality_features:
        if col in X_train_processed.columns:
            X_train_processed[col] = X_train_processed[col].map(train_ordinal_mapping)

    if 'BsmtExposure' in X_train_processed.columns:
        X_train_processed['BsmtExposure'] = X_train_processed['BsmtExposure'].map(train_exposure_mapping)

    for col in ['BsmtFinType1', 'BsmtFinType2']:
        if col in X_train_processed.columns:
            X_train_processed[col] = X_train_processed[col].map(train_bsmtfin_mapping)

    # High cardinality categorical features - use target encoding for Neighborhood
    # Calculate mean target for each neighborhood
    neighborhood_means = train_df.groupby('Neighborhood')['SalePrice'].mean()
    X_train_processed['Neighborhood_Encoded'] = X_train_processed['Neighborhood'].map(neighborhood_means)

    # Drop original Neighborhood
    X_train_processed = X_train_processed.drop('Neighborhood', axis=1)

    # Remaining categorical features - HistGradientBoosting handles them natively
    # Just need to mark them as categorical
    train_remaining_cats = [col for col in X_train_processed.select_dtypes(include=['object']).columns]

    # For HistGradientBoosting, convert remaining categoricals to category dtype
    for col in train_remaining_cats:
        X_train_processed[col] = X_train_processed[col].astype('category')

    # Fill NaNs for numerical features
    for col in X_train_processed.select_dtypes(include=['float64', 'int64']).columns:
        X_train_processed[col] = X_train_processed[col].fillna(X_train_processed[col].median())

    X_train_processed, y_train
    return X_train_processed, col, neighborhood_means, y_train


@app.cell
def _(
    HistGradientBoostingRegressor,
    KFold,
    X_train_processed,
    cross_val_score,
    y_train,
):
    # Set up HistGradientBoostingRegressor with optimal hyperparameters
    model = HistGradientBoostingRegressor(
        max_iter=500,
        max_depth=10,
        learning_rate=0.05,
        min_samples_leaf=20,
        l2_regularization=0.1,
        max_bins=255,
        categorical_features='from_dtype',  # Auto-detect categorical features
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        verbose=0
    )

    # Use KFold CV (stratified not needed for regression, KFold is ideal)
    kfold = KFold(n_splits=10, shuffle=True, random_state=42)

    # Cross-validation with RMSE scoring
    cv_scores = cross_val_score(
        model, 
        X_train_processed, 
        y_train, 
        cv=kfold, 
        scoring='neg_root_mean_squared_error',
        n_jobs=-1
    )

    # Convert to positive RMSE
    cv_rmse = -cv_scores

    cv_results = {
        'Mean CV RMSE': cv_rmse.mean(),
        'Std CV RMSE': cv_rmse.std(),
        'Min CV RMSE': cv_rmse.min(),
        'Max CV RMSE': cv_rmse.max(),
        'All CV Scores': cv_rmse
    }

    cv_results
    return cv_results, model


@app.cell
def _(X_train_processed, cv_results, mo, model, np, y_train):
    # Train final model on full dataset
    model.fit(X_train_processed, y_train)

    # Get predictions
    y_train_pred = model.predict(X_train_processed)

    # Calculate metrics (convert back from log space)
    train_rmse = np.sqrt(np.mean((np.expm1(y_train) - np.expm1(y_train_pred))**2))
    train_r2 = 1 - (np.sum((np.expm1(y_train) - np.expm1(y_train_pred))**2) / 
                     np.sum((np.expm1(y_train) - np.mean(np.expm1(y_train)))**2))

    mo.md(f"""
    ## Model Performance

    **Cross-Validation (10-Fold):**
    - Mean CV RMSE (log space): {cv_results['Mean CV RMSE']:.4f}
    - Std CV RMSE: {cv_results['Std CV RMSE']:.4f}

    **Training Set Performance:**
    - RMSE (actual prices): ${train_rmse:,.2f}
    - R² Score: {train_r2:.4f}

    **Model:** HistGradientBoostingRegressor with categorical support
    """)
    return


@app.cell
def _(col, neighborhood_means, np, test_df):
    # Process test set with same transformations as training set
    X_test = test_df.drop(['Id'], axis=1)
    test_ids = test_df['Id']

    # Apply same ordinal encodings
    test_ordinal_quality_features = ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 
                                'HeatingQC', 'KitchenQual', 'FireplaceQu', 'GarageQual', 'GarageCond']

    test_ordinal_mapping = {
        'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1, np.nan: 0
    }

    test_exposure_mapping = {'Gd': 4, 'Av': 3, 'Mn': 2, 'No': 1, np.nan: 0}
    test_bsmtfin_mapping = {'GLQ': 6, 'ALQ': 5, 'BLQ': 4, 'Rec': 3, 'LwQ': 2, 'Unf': 1, np.nan: 0}

    X_test_processed = X_test.copy()

    # Apply ordinal encodings
    for _col in test_ordinal_quality_features:
        if _col in X_test_processed.columns:
            X_test_processed[_col] = X_test_processed[_col].map(test_ordinal_mapping)

    if 'BsmtExposure' in X_test_processed.columns:
        X_test_processed['BsmtExposure'] = X_test_processed['BsmtExposure'].map(test_exposure_mapping)

    for _col in ['BsmtFinType1', 'BsmtFinType2']:
        if _col in X_test_processed.columns:
            X_test_processed[_col] = X_test_processed[_col].map(test_bsmtfin_mapping)

    # Apply neighborhood target encoding using training set means
    X_test_processed['Neighborhood_Encoded'] = X_test_processed['Neighborhood'].map(neighborhood_means)

    # Fill NaN for neighborhoods not seen in training (use global mean)
    test_global_mean = neighborhood_means.mean()
    X_test_processed['Neighborhood_Encoded'] = X_test_processed['Neighborhood_Encoded'].fillna(test_global_mean)

    # Drop original Neighborhood
    X_test_processed = X_test_processed.drop('Neighborhood', axis=1)

    # Convert remaining categoricals to category dtype
    test_remaining_cats = [_col for _col in X_test_processed.select_dtypes(include=['object']).columns]
    for _col in test_remaining_cats:
        X_test_processed[_col] = X_test_processed[_col].astype('category')

    # Fill NaNs for numerical features
    for _col in X_test_processed.select_dtypes(include=['float64', 'int64']).columns:
        X_test_processed[_col] = X_test_processed[_col].fillna(X_test_processed[col].median())

    X_test_processed
    return X_test_processed, test_ids


@app.cell
def _(X_test_processed, mo, model, np, pd, test_ids):
    # Make predictions on test set
    y_test_pred_log = model.predict(X_test_processed)

    # Convert from log space back to actual prices
    y_test_pred = np.expm1(y_test_pred_log)

    # Create submission dataframe
    submission = pd.DataFrame({
        'Id': test_ids,
        'SalePrice': y_test_pred
    })

    # Display results
    mo.vstack([
        mo.md(f"""
        ## Test Set Predictions

        - **Number of predictions:** {len(y_test_pred):,}
        - **Mean predicted price:** ${y_test_pred.mean():,.2f}
        - **Median predicted price:** ${np.median(y_test_pred):,.2f}
        - **Min predicted price:** ${y_test_pred.min():,.2f}
        - **Max predicted price:** ${y_test_pred.max():,.2f}
        """),
        submission.head(10)
    ])
    return (submission,)


@app.cell
def _(DATA_DIR, submission):
    # Save submission file
    submission.to_csv(DATA_DIR / 'submission.csv', index=False)
    return


if __name__ == "__main__":
    app.run()
