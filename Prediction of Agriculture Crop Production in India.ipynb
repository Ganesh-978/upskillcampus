import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

# Set visual style for EDA reports
sns.set_theme(style="darkgrid")
plt.rcParams["figure.figsize"] = (12, 6)

print("=== STAGE 1: PROFESSIONAL DATA COHESION & INTEGRATION ===")

# Simulated file paths based on 'Screenshot_20260610-160126_My Files.jpg'
# Replace strings with target absolute paths if directory updates
FILE_COST_YIELD = "datafile (1).csv"
FILE_TIMELINE_PROD = "datafile (2).csv"
FILE_VARIETY_ZONE = "datafile (3).csv"

def load_and_sanitize_sources():
    if not (os.path.exists(FILE_COST_YIELD) and os.path.exists(FILE_VARIETY_ZONE)):
        raise FileNotFoundError("Critical source CSV data tables are missing from work directory.")
        
    # Read Core Cost and Yield Matrix
    df_cost = pd.read_csv(FILE_COST_YIELD)
    # Clean up structural naming inconsistencies visible in spreadsheet captures
    df_cost.columns = df_cost.columns.str.strip()
    df_cost['Crop'] = df_cost['Crop'].str.strip().str.upper()
    df_cost['State'] = df_cost['State'].str.strip()
    
    # Read Environmental Recommendations File
    df_zone = pd.read_csv(FILE_VARIETY_ZONE)
    df_zone.columns = df_zone.columns.str.strip()
    df_zone['Crop'] = df_zone['Crop'].str.strip().str.upper()
    
    print(f"-> Base Cost Profile matrix dimensions: {df_cost.shape}")
    print(f"-> Agro-climatic Variety recommendation entries: {df_zone.shape}")
    
    # Perform deterministic merge on the common descriptive index: 'Crop'
    # We maintain an internal merge mechanism to prevent record truncation
    merged_warehouse = pd.merge(df_cost, df_zone, on="Crop", how="inner")
    print(f"-> Integrated Enterprise Warehouse Shape: {merged_warehouse.shape}\n")
    return merged_warehouse

df_raw = load_and_sanitize_sources()

print("=== STAGE 2: ROBUST FEATURE ENGINEERING & DATA CLEANSING ===")

def process_and_engineer_features(df):
    processed_df = df.copy()
    
    # Standardize column naming systems for regression consistency
    processed_df.rename(columns={
        'Cost of Cultivation (`/Hectare) A2+FL': 'Cost_Cultivation_A2_FL',
        'Cost of Cultivation (`/Hectare) C2': 'Cost_Cultivation_C2',
        'Cost of Production (`/Quintal)': 'Cost_Production',
        'Yield (Quintal/ Hectare)': 'Yield_Target'
    }, inplace=True, errors='ignore')
    
    # Handle implicit schema shifts dynamically
    # Map raw structural names if structural code changes across execution contexts
    target_mappings = {
        'Cost of Cu': 'Cost_Cultivation_A2_FL', 
        'Cost of Cu.1': 'Cost_Cultivation_C2',
        'Cost of Pr': 'Cost_Production',
        'Yield (Quintal/ Hectare)': 'Yield_Target'
    }
    for old_col, new_col in target_mappings.items():
        if old_col in processed_df.columns:
            processed_df.rename(columns={old_col: new_col}, inplace=True)

    # Impute missing records cleanly across numeric distributions using median values
    numeric_cols = processed_df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        if processed_df[col].isnull().sum() > 0:
            median_val = processed_df[col].median()
            processed_df[col].fillna(median_val, inplace=True)
            
    # Remove text anomalies from categorical columns
    categorical_cols = ['Crop', 'State', 'Variety', 'Season/ duration', 'Recommended Zone']
    for col in categorical_cols:
        if col in processed_df.columns:
            processed_df[col] = processed_df[col].fillna('UNSPECIFIED').astype(str).str.strip()

    # Address outlier variance using log transformation on highly skewed metrics
    if 'Cost_Production' in processed_df.columns:
        processed_df['Log_Cost_Production'] = np.log1p(processed_df['Cost_Production'])
        
    return processed_df

df_engineered = process_and_engineer_features(df_raw)

print("=== STAGE 3: AUTOMATED EXPLORATORY VISUALIZATION ===")

def export_eda_visualizations(df):
    os.makedirs("eda_outputs", exist_ok=True)
    
    # 1. State vs Yield Matrix
    plt.figure()
    sns.barplot(data=df, x="Yield_Target", y="State", hue="Crop", errorbar=None)
    plt.title("Yield Analysis Ordered By State and Crop Variety")
    plt.tight_layout()
    plt.savefig("eda_outputs/state_yield_distribution.png", dpi=300)
    plt.close()
    
    # 2. Financial Feature Correlation Heatmap
    plt.figure()
    numeric_sub = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_sub.corr(), annot=True, cmap="YlGnBu", fmt=".2f", linewidths=0.5)
    plt.title("Agricultural Economic Correlation Index Matrix")
    plt.tight_layout()
    plt.savefig("eda_outputs/feature_correlation_matrix.png", dpi=300)
    plt.close()
    
    print("-> Successfully saved publication-ready graphics to 'eda_outputs/'.\n")

export_eda_visualizations(df_engineered)

print("=== STAGE 4: MODELING ISOLATION & PREPROCESSING PIPELINES ===")

# Isolate features from targets
X = df_engineered.drop(columns=['Yield_Target'], errors='ignore')
y = df_engineered['Yield_Target']

# Isolate feature schemas for different pipeline treatments
categorical_features = ['Crop', 'State', 'Variety', 'Season/ duration']
numeric_features = [col for col in X.select_dtypes(include=[np.number]).columns if col != 'Yield_Target']

# Filter schemas to match available runtime variables
categorical_features = [f for f in categorical_features if f in X.columns]

# Construct robust column preprocessing workflows
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Train-test validation split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"-> Train Feature Dimensions: {X_train.shape} | Train Labels: {y_train.shape}")
print(f"-> Evaluation Feature Dimensions: {X_test.shape} | Evaluation Labels: {y_test.shape}\n")

print("=== STAGE 5: ESTIMATOR EVALUATION WITH HYPERPARAMETER OPTIMIZATION ===")

# Create unified execution pipeline pairing preprocessor and regression estimator
full_ml_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(random_state=42))
])

# Establish parameters for cross-validation grid search
param_grid = {
    'regressor__n_estimators': [50, 100, 200],
    'regressor__max_depth': [None, 10, 20],
    'regressor__min_samples_split': [2, 5]
}

print("-> Initiating Grid Search Optimization over 5 structural folds...")
cv_strategy = KFold(n_splits=5, shuffle=True, random_state=42)
grid_search = GridSearchCV(full_ml_pipeline, param_grid, cv=cv_strategy, scoring='r2', n_jobs=-1)
grid_search.fit(X_train, y_train)

best_production_model = grid_search.best_estimator_
print(f"-> Optimal Model Parameters Located: {grid_search.best_params_}\n")

print("=== STAGE 6: FINAL MODEL PERFORMANCE ASSESSMENT ===")

y_pred = best_production_model.predict(X_test)

# Calculate evaluation metrics
computed_r2 = r2_score(y_test, y_pred)
computed_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
computed_mae = mean_absolute_error(y_test, y_pred)

print(f"====== TESTING METRICS ======")
print(f"Coefficient of Determination (R2 Score) : {computed_r2:.4f}")
print(f"Root Mean Squared Error (RMSE)         : {computed_rmse:.4f}")
print(f"Mean Absolute Error (MAE)              : {computed_mae:.4f}")
print(f"=============================")

# Export trained pipeline infrastructure for production deployment
model_filename = 'crop_production_predictor.pkl'
joblib.dump(best_production_model, model_filename)
print(f"\n[SUCCESS] Production pipeline saved to disc as: '{model_filename}'")
