# coding: utf-8

# ### Combined and Corrected Pamboukian Theorem Analysis ###
# ### Target: Homicides_per_100k ###

# This script combines all the analysis from the Jupyter Notebook into a single file.
# The target variable has been changed to 'Homicides_per_100k'.
# All features containing '_log' have been removed to ensure a clean feature set.

import os
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, GridSearchCV, train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from scipy import stats
import pickle

# --- Configuration ---
TARGET_VARIABLE = 'Homicides_per_100k'
RUN_RANDOM_FOREST = False  # Set to True if you want to run Random Forest (takes time)
LOAD_SAVED_RESULTS = True  # Set to True to load saved results instead of recomputing
N_ITERATIONS = 10  # Number of different random seeds to test variance
BASE_RANDOM_STATE = 42  # Base seed for reproducibility
print(f"--- Analysis started. Target variable: {TARGET_VARIABLE} ---")
print(f"🎯 Enhanced with ROBUST VARIANCE: {N_ITERATIONS} iterations for stability analysis")

# Check for saved results
script_dir = os.path.dirname(os.path.abspath(__file__))
saved_results_file = os.path.join(script_dir, 'robust_analysis_results.pkl')
load_from_saved = LOAD_SAVED_RESULTS and os.path.exists(saved_results_file)

if load_from_saved:
    print("🔄 Loading saved robust analysis results...")
    with open(saved_results_file, 'rb') as f:
        saved_data = pickle.load(f)
    print("✅ Saved results loaded successfully!")
else:
    print("🔄 No saved results found or LOAD_SAVED_RESULTS=False. Will run full analysis...")
    saved_data = None

# --- Data Loading ---
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "OECD_Dataset_Regression_Ready.csv")
df = pd.read_csv(csv_path)

# Add log transformation for GDP_per_capita for better interpretability
df['GDP_per_capita_log'] = np.log(df['GDP_per_capita'])
print(f"Added log transformation for GDP_per_capita (range: {df['GDP_per_capita_log'].min():.2f} to {df['GDP_per_capita_log'].max():.2f})")

# --- Descriptive Statistics for Key Analysis Variables ---
print("\n" + "="*80)
print("DESCRIPTIVE STATISTICS - KEY ANALYSIS VARIABLES")
print("="*80)

# Define the 7 key variables used in the analysis
analysis_vars = [
    'Homicides_per_100k', 'GDP_per_capita_log', 'Unemployment', 
    'Health_Coverage_Index', 'Corruption', 'Alcohol_Consumption_Liters',
    'Tertiary_Education_Years', 'Urbanization_Percent'
]

# Generate descriptive statistics
import scipy.stats as stats
desc_stats = df[analysis_vars].describe()
desc_stats.loc['missing'] = df[analysis_vars].isnull().sum()
desc_stats.loc['skewness'] = df[analysis_vars].apply(lambda x: stats.skew(x.dropna())).round(3)

# Reorder for clarity
stat_order = ['count', 'missing', 'mean', 'std', 'min', '25%', '50%', '75%', 'max', 'skewness']
desc_stats = desc_stats.reindex(stat_order)

print(desc_stats.round(3))

# Save descriptive statistics to Excel
desc_stats_filename = os.path.join(script_dir, 'descriptive_statistics.xlsx')
desc_stats.round(3).to_excel(desc_stats_filename, sheet_name='Descriptive_Statistics')
print(f"\n✅ Descriptive statistics saved to: {desc_stats_filename}")

print("\n" + "="*80)

# --- Feature Engineering ---
# Dynamically find and exclude all columns with '_log' in their name, except our new GDP log.
log_cols_to_exclude = [col for col in df.columns if '_log' in col and col != 'GDP_per_capita_log']
print(f"\nExcluding the following log features: {log_cols_to_exclude}")

# Define base columns and the new target variable for exclusion from the feature set.
base_exclude_cols = ['4', 'Country Code', 'Year', 'Period', 'Region', 
                     'GDP_Category', 'Violence_Category', 'Urbanization_Category', 
                     'Education_Category', 'GDP_per_capita']  # Exclude original GDP, use log version
final_exclude_list = base_exclude_cols + log_cols_to_exclude + [TARGET_VARIABLE]

# #### Part 1: Initial OLS Regression Analysis ####
print("\n=========================================================")
print("Part 1: OLS Regression")
print("=========================================================")

# Prepare data for OLS regression
predictors_ols = [col for col in df.columns if col not in final_exclude_list]
X_ols_raw = df[predictors_ols]
y_ols_raw = df[TARGET_VARIABLE]

# Drop rows where any of the used columns have NaN values
combined_ols = pd.concat([X_ols_raw, y_ols_raw], axis=1).dropna()
X_ols = sm.add_constant(combined_ols[predictors_ols])
y_ols = combined_ols[TARGET_VARIABLE]

# Fit and display the full OLS model
model_ols = sm.OLS(y_ols, X_ols).fit()
print("\n=== Full OLS Model Summary ===")
print(model_ols.summary())

# #### Part 1B: Enhanced OLS with Interaction Term ####
print("\n=========================================================")
print("Part 1B: Enhanced OLS with Unemployment × Health Coverage Interaction")
print("=========================================================")

# Create the interaction term
df_interaction = df.copy()
df_interaction['Unemployment_x_Health_Coverage'] = df_interaction['Unemployment'] * df_interaction['Health_Coverage_Index']

# Prepare data for enhanced OLS regression (including the interaction term)
predictors_enhanced = [col for col in df_interaction.columns if col not in final_exclude_list]
X_enhanced_raw = df_interaction[predictors_enhanced]
y_enhanced_raw = df_interaction[TARGET_VARIABLE]

# Drop rows where any of the used columns have NaN values
combined_enhanced = pd.concat([X_enhanced_raw, y_enhanced_raw], axis=1).dropna()
X_enhanced = sm.add_constant(combined_enhanced[predictors_enhanced])
y_enhanced = combined_enhanced[TARGET_VARIABLE]

# Fit and display the enhanced OLS model
model_enhanced = sm.OLS(y_enhanced, X_enhanced).fit()
print("\n=== Enhanced OLS Model with Interaction Summary ===")
print(model_enhanced.summary())

# Calculate MAE and RMSE for OLS models
print("\n=== OLS Model Performance Metrics ===")

# Calculate predictions for Model 1 (Base OLS)
y_pred_ols = model_ols.predict(X_ols)
mae_ols = mean_absolute_error(y_ols, y_pred_ols)
rmse_ols = root_mean_squared_error(y_ols, y_pred_ols)

print(f"Model 1 (Base OLS):")
print(f"  R²:   {model_ols.rsquared:.4f}")
print(f"  MAE:  {mae_ols:.2f}")
print(f"  RMSE: {rmse_ols:.2f}")

# Calculate predictions for Model 2 (Enhanced OLS with interaction)
y_pred_enhanced = model_enhanced.predict(X_enhanced)
mae_enhanced = mean_absolute_error(y_enhanced, y_pred_enhanced)
rmse_enhanced = root_mean_squared_error(y_enhanced, y_pred_enhanced)

print(f"\nModel 2 (Enhanced OLS with Interaction):")
print(f"  R²:   {model_enhanced.rsquared:.4f}")
print(f"  MAE:  {mae_enhanced:.2f}")
print(f"  RMSE: {rmse_enhanced:.2f}")

# Compare models
print("\n=== Model Comparison ===")
print(f"Original OLS R²:  {model_ols.rsquared:.4f}")
print(f"Enhanced OLS R²:  {model_enhanced.rsquared:.4f}")
print(f"R² Improvement:   {model_enhanced.rsquared - model_ols.rsquared:.4f}")
print(f"Adjusted R² Original: {model_ols.rsquared_adj:.4f}")
print(f"Adjusted R² Enhanced: {model_enhanced.rsquared_adj:.4f}")
print(f"Adjusted R² Improvement: {model_enhanced.rsquared_adj - model_ols.rsquared_adj:.4f}")
print(f"MAE Improvement:  {mae_ols - mae_enhanced:.2f} (lower is better)")
print(f"RMSE Improvement: {rmse_ols - rmse_enhanced:.2f} (lower is better)")

# #### Model Comparison Matrix ####
print("\n=========================================================")
print("REGRESSION RESULTS COMPARISON MATRIX")
print("=========================================================")

# We only need TWO models for comparison as requested:
# Model 1: Base OLS 
# Model 2: Base OLS + Unemployment × Health Coverage interaction

# Create comparison matrix for the two models
print("\n" + "="*90)
print(f"{'Variable':<30} {'Model 1 (Base)':<30} {'Model 2 (+ Interaction)':<30}")
print("="*90)

def format_result(coeff, pvalue):
    if coeff is None or pvalue is None:
        return "—"
    stars = ""
    if pvalue < 0.001:
        stars = "***"
    elif pvalue < 0.01:
        stars = "**"
    elif pvalue < 0.05:
        stars = "*"
    elif pvalue < 0.1:
        stars = "†"
    return f"{coeff:.4f}{stars} ({pvalue:.3f})"

def get_coeff_safe(model, var_name):
    try:
        if var_name in model.params.index:
            return model.params[var_name], model.pvalues[var_name]
        else:
            return None, None
    except:
        return None, None

# Key variables for the matrix (only include the interaction we actually want)
variables = ['const', 'GDP_per_capita_log', 'Unemployment', 'Health_Coverage_Index', 
            'Corruption', 'Alcohol_Consumption_Liters', 'Tertiary_Education_Years', 
            'Urbanization_Percent', 'Unemployment_x_Health_Coverage']

for var in variables:
    # Get coefficients and p-values for each model
    coeff1, pval1 = get_coeff_safe(model_ols, var)
    coeff2, pval2 = get_coeff_safe(model_enhanced, var)
    
    # Format results
    result1 = format_result(coeff1, pval1)
    result2 = format_result(coeff2, pval2)
    
    print(f"{var:<30} {result1:<30} {result2:<30}")

# Model statistics
print("="*90)
print(f"{'Observations':<30} {str(len(y_ols)):<30} {str(len(y_enhanced)):<30}")
print(f"{'R²':<30} {str(round(model_ols.rsquared,4)):<30} {str(round(model_enhanced.rsquared,4)):<30}")
print(f"{'Adjusted R²':<30} {str(round(model_ols.rsquared_adj,4)):<30} {str(round(model_enhanced.rsquared_adj,4)):<30}")
print(f"{'F-statistic':<30} {str(round(model_ols.fvalue,2)):<30} {str(round(model_enhanced.fvalue,2)):<30}")
print("="*90)
print("Significance levels: *** p<0.001, ** p<0.01, * p<0.05, † p<0.1")
print("Numbers in parentheses are p-values")

# Create Excel export (only the two models)
comparison_data = []
for var in variables:
    coeff1, pval1 = get_coeff_safe(model_ols, var)
    coeff2, pval2 = get_coeff_safe(model_enhanced, var)
    
    comparison_data.append({
        'Variable': var,
        'Model_1_Coeff': coeff1,
        'Model_1_PValue': pval1,
        'Model_2_Coeff': coeff2,
        'Model_2_PValue': pval2
    })

# Add model fit statistics
fit_stats = [
    ('R_squared', model_ols.rsquared, model_enhanced.rsquared),
    ('Adj_R_squared', model_ols.rsquared_adj, model_enhanced.rsquared_adj),
    ('F_statistic', model_ols.fvalue, model_enhanced.fvalue),
    ('Observations', len(y_ols), len(y_enhanced))
]

for stat_name, val1, val2 in fit_stats:
    comparison_data.append({
        'Variable': stat_name,
        'Model_1_Coeff': val1, 'Model_1_PValue': None,
        'Model_2_Coeff': val2, 'Model_2_PValue': None
    })

# Save to Excel
comparison_df = pd.DataFrame(comparison_data)
comparison_filename = os.path.join(script_dir, 'model_comparison_matrix.xlsx')
comparison_df.to_excel(comparison_filename, sheet_name='Model_Comparison', index=False)
print(f"\n✅ Model comparison matrix saved to: {comparison_filename}")

# Interpretation
print("\n" + "="*80)
print("MODEL COMPARISON INTERPRETATION:")
print("="*80)
print("Model 1 (Base): OLS with main predictors")
print("Model 2 (+ Interaction): Adds Unemployment × Health Coverage interaction")
print("")
print("Key Findings:")
print(f"• R² improvement from Model 1 to 2: {model_enhanced.rsquared - model_ols.rsquared:.4f}")
print(f"• Model 2 has {'better' if model_enhanced.rsquared_adj > model_ols.rsquared_adj else 'worse'} Adjusted R²")
print("="*80)

# #### Part 2: Random Forest with Nested Cross-Validation ####
if RUN_RANDOM_FOREST and not load_from_saved:
    print("\n\n=========================================================")
    print("Part 2: Random Forest with Nested Cross-Validation")
    print("=========================================================")

    # Prepare data for Random Forest (using ORIGINAL df without interaction terms)
    # Random Forest can naturally capture interactions, so we don't need manual interaction terms
    df_original = pd.read_csv(csv_path)  # Re-load original data
    df_original['GDP_per_capita_log'] = np.log(df_original['GDP_per_capita'])  # Add only the log transformation
    
    # Use original features without any interaction terms
    original_exclude_list = ['4', 'Country Code', 'Year', 'Period', 'Region', 
                           'GDP_Category', 'Violence_Category', 'Urbanization_Category', 
                           'Education_Category', 'GDP_per_capita', 'Homicides_per_100k_log', 
                           'Alcohol_Consumption_log', 'Tertiary_Education_log', TARGET_VARIABLE]
    
    features_rf = [col for col in df_original.columns if col not in original_exclude_list]
    df_clean_rf = df_original[features_rf + [TARGET_VARIABLE]].dropna()
    X_rf = df_clean_rf[features_rf]
    y_rf = df_clean_rf[TARGET_VARIABLE]

    print(f"\nRandom Forest using {len(features_rf)} original features (no interaction terms):")
    print(f"Features: {features_rf}")

    outer_cv = KFold(n_splits=10, shuffle=True, random_state=42)
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [5, 10, 20],
        'min_samples_split': [2, 5, 10]
    }
    results_rf = []

    print(f"\nRunning ROBUST Cross-Validation with {N_ITERATIONS} iterations...")
    print("🎯 Goal: Stable feature importance + performance with uncertainty quantification")
    
    # Store results across all iterations
    all_iterations_results = []
    all_r2_means = []
    all_mae_means = []
    all_rmse_means = []
    all_feature_importances = []
    
    for iteration in range(N_ITERATIONS):
        current_seed = BASE_RANDOM_STATE + iteration * 100
        print(f"\n--- ITERATION {iteration + 1}/{N_ITERATIONS} (seed={current_seed}) ---")
        
        outer_cv = KFold(n_splits=10, shuffle=True, random_state=current_seed)
        iteration_results = []
        iteration_importances = []
        
    for fold, (train_ix, test_ix) in enumerate(outer_cv.split(X_rf)):
        X_train, X_test = X_rf.iloc[train_ix], X_rf.iloc[test_ix]
        y_train, y_test = y_rf.iloc[train_ix], y_rf.iloc[test_ix]

        inner_cv = KFold(n_splits=10, shuffle=True, random_state=current_seed)
        model = RandomForestRegressor(random_state=current_seed)
        grid_search = GridSearchCV(model, param_grid, cv=inner_cv, scoring='r2', n_jobs=-1)
        grid_search.fit(X_train, y_train)

        best_model = grid_search.best_estimator_
        y_pred = best_model.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = root_mean_squared_error(y_test, y_pred)

        iteration_results.append({
            'iteration': iteration + 1, 'seed': current_seed, 'fold': fold + 1,
            'best_params': grid_search.best_params_, 'r2': r2, 'mae': mae, 'rmse': rmse
        })
        iteration_importances.append(best_model.feature_importances_)

        # Calculate iteration summary
        iter_r2s = [r['r2'] for r in iteration_results]
        iter_maes = [r['mae'] for r in iteration_results]
        iter_rmses = [r['rmse'] for r in iteration_results]
        
        iter_r2_mean = np.mean(iter_r2s)
        iter_mae_mean = np.mean(iter_maes)
        iter_rmse_mean = np.mean(iter_rmses)
        iter_importance_mean = np.mean(iteration_importances, axis=0)
        
        all_r2_means.append(iter_r2_mean)
        all_mae_means.append(iter_mae_mean)
        all_rmse_means.append(iter_rmse_mean)
        all_feature_importances.append(iter_importance_mean)
        all_iterations_results.extend(iteration_results)
        
        print(f"Iteration {iteration + 1} Results: R²={iter_r2_mean:.3f}, MAE={iter_mae_mean:.2f}, RMSE={iter_rmse_mean:.2f}")

    # Calculate robust summary statistics
    final_stats = {
        'R2_mean': np.mean(all_r2_means), 'R2_std': np.std(all_r2_means),
        'R2_min': np.min(all_r2_means), 'R2_max': np.max(all_r2_means),
        'MAE_mean': np.mean(all_mae_means), 'MAE_std': np.std(all_mae_means),
        'MAE_min': np.min(all_mae_means), 'MAE_max': np.max(all_mae_means),
        'RMSE_mean': np.mean(all_rmse_means), 'RMSE_std': np.std(all_rmse_means),
        'RMSE_min': np.min(all_rmse_means), 'RMSE_max': np.max(all_rmse_means)
    }
    
    # Calculate robust feature importance
    robust_feature_importance = np.mean(all_feature_importances, axis=0)
    feature_importance_std = np.std(all_feature_importances, axis=0)
    
    # Save all robust analysis results
    print("\n💾 Saving robust analysis results for future use...")
    robust_results = {
        'final_stats': final_stats,
        'robust_feature_importance': robust_feature_importance,
        'feature_importance_std': feature_importance_std,
        'all_r2_means': all_r2_means,
        'all_mae_means': all_mae_means,
        'all_rmse_means': all_rmse_means,
        'all_feature_importances': all_feature_importances,
        'all_iterations_results': all_iterations_results,
        'feature_names': X_rf.columns.tolist(),
        'X_rf': X_rf,
        'y_rf': y_rf,
        'N_ITERATIONS': N_ITERATIONS,
        'TARGET_VARIABLE': TARGET_VARIABLE
    }
    
    with open(saved_results_file, 'wb') as f:
        pickle.dump(robust_results, f)
    print(f"✅ Results saved to: {saved_results_file}")
    print("🎯 Next time, set LOAD_SAVED_RESULTS=True to skip computation!")
    
    print("\n" + "="*80)
    print("🎯 ROBUST RANDOM FOREST RESULTS (Multiple Iterations)")
    print("="*80)
    print(f"R² = {final_stats['R2_mean']:.3f} ± {final_stats['R2_std']:.3f} (range: {final_stats['R2_min']:.3f} - {final_stats['R2_max']:.3f})")
    print(f"MAE = {final_stats['MAE_mean']:.2f} ± {final_stats['MAE_std']:.2f} (range: {final_stats['MAE_min']:.2f} - {final_stats['MAE_max']:.2f})")
    print(f"RMSE = {final_stats['RMSE_mean']:.2f} ± {final_stats['RMSE_std']:.2f} (range: {final_stats['RMSE_min']:.2f} - {final_stats['RMSE_max']:.2f})")
    
    # Confidence intervals (95%)
    from scipy.stats import t
    n = len(all_r2_means)
    confidence_level = 0.95
    t_value = t.ppf((1 + confidence_level) / 2, n - 1)
    
    r2_margin = t_value * final_stats['R2_std'] / np.sqrt(n)
    mae_margin = t_value * final_stats['MAE_std'] / np.sqrt(n)
    rmse_margin = t_value * final_stats['RMSE_std'] / np.sqrt(n)
    
    print(f"\n📊 95% CONFIDENCE INTERVALS:")
    print(f"R²: [{final_stats['R2_mean'] - r2_margin:.3f}, {final_stats['R2_mean'] + r2_margin:.3f}]")
    print(f"MAE: [{final_stats['MAE_mean'] - mae_margin:.2f}, {final_stats['MAE_mean'] + mae_margin:.2f}]")
    print(f"RMSE: [{final_stats['RMSE_mean'] - rmse_margin:.2f}, {final_stats['RMSE_mean'] + rmse_margin:.2f}]")
    
    # Coefficient of Variation
    r2_cv = final_stats['R2_std'] / final_stats['R2_mean'] * 100
    mae_cv = final_stats['MAE_std'] / final_stats['MAE_mean'] * 100
    rmse_cv = final_stats['RMSE_std'] / final_stats['RMSE_mean'] * 100
    
    print(f"\n📈 COEFFICIENT OF VARIATION (stability assessment):")
    print(f"R² CV: {r2_cv:.1f}% ({'Low' if r2_cv < 5 else 'Medium' if r2_cv < 10 else 'High'} variability)")
    print(f"MAE CV: {mae_cv:.1f}% ({'Low' if mae_cv < 5 else 'Medium' if mae_cv < 10 else 'High'} variability)")
    print(f"RMSE CV: {rmse_cv:.1f}% ({'Low' if rmse_cv < 5 else 'Medium' if rmse_cv < 10 else 'High'} variability)")
    
    print("\n📊 ROBUST FEATURE IMPORTANCE RANKING:")
    feature_names = X_rf.columns
    for i, (name, importance, std) in enumerate(zip(feature_names, robust_feature_importance, feature_importance_std)):
        print(f"{i+1:2d}. {name:<25} {importance:.3f} ± {std:.3f} ({importance*100:.1f}% ± {std*100:.1f}%)")
    
    # For compatibility with original code, create summary_rf with robust values
    summary_rf = {
        'R2_mean': final_stats['R2_mean'], 'R2_std': final_stats['R2_std'],
        'MAE_mean': final_stats['MAE_mean'], 'MAE_std': final_stats['MAE_std'],
        'RMSE_mean': final_stats['RMSE_mean'], 'RMSE_std': final_stats['RMSE_std']
    }
    
    # Create results_rf for compatibility (using last iteration as representative)
    results_rf = all_iterations_results[-10:]  # Last 10 folds from final iteration

    # #### Part 3: Model Comparison Setup ####
    print("\n\n=========================================================")
    print("Part 3: Model Comparison (Linear vs. Random Forest)")
    print("=========================================================")

    X_train_comp, X_test_comp, y_train_comp, y_test_comp = train_test_split(X_rf, y_rf, test_size=0.2, random_state=42)

    # --- Linear Regression ---
    lr_model = LinearRegression()
    lr_model.fit(X_train_comp, y_train_comp)
    y_pred_lr = lr_model.predict(X_test_comp)
    r2_lr = r2_score(y_test_comp, y_pred_lr)
    mae_lr = mean_absolute_error(y_test_comp, y_pred_lr)
    rmse_lr = root_mean_squared_error(y_test_comp, y_pred_lr)

    print("\n--- Linear Regression on Test Set ---")
    print(f"R2:   {r2_lr:.4f}")
    print(f"MAE:  {mae_lr:.2f}")
    print(f"RMSE: {rmse_lr:.2f}")

    # --- Random Forest (trained on the same split) ---
    # Find the best overall parameters from the CV results to use for the final model
    # Here we'll just use a common result, but a more advanced method could be used
    rf_model_comp = RandomForestRegressor(n_estimators=100, min_samples_split=2, max_depth=20, random_state=42)
    rf_model_comp.fit(X_train_comp, y_train_comp)
    y_pred_rf = rf_model_comp.predict(X_test_comp)
    r2_rf = r2_score(y_test_comp, y_pred_rf)
    mae_rf = mean_absolute_error(y_test_comp, y_pred_rf)
    rmse_rf = root_mean_squared_error(y_test_comp, y_pred_rf)

    print("\n--- Random Forest on Test Set ---")
    print(f"R2:   {r2_rf:.4f}")
    print(f"MAE:  {mae_rf:.2f}")
    print(f"RMSE: {rmse_rf:.2f}")

    # #### Part 4: Clean Individual Visualizations ####
    print("\n\n=========================================================")
    print("Part 4: Creating 5 Clean Individual Plots")
    print("=========================================================")

    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")

    # 1. Model Performance Comparison
    print("Creating Plot 1: Model Performance Comparison...")
    plt.figure(figsize=(10, 6))
    models = ['Linear Regression', 'Random Forest (Robust)']
    r2_scores = [r2_lr, final_stats['R2_mean']]
    mae_scores = [mae_lr, final_stats['MAE_mean']]
    rmse_scores = [rmse_lr, final_stats['RMSE_mean']]

    x = np.arange(len(models))
    width = 0.25

    bars1 = plt.bar(x - width, r2_scores, width, label='R²', alpha=0.8, color='skyblue')
    bars2 = plt.bar(x, [m/max(mae_scores) for m in mae_scores], width, label='MAE (normalized)', alpha=0.8, color='lightcoral')
    bars3 = plt.bar(x + width, [r/max(rmse_scores) for r in rmse_scores], width, label='RMSE (normalized)', alpha=0.8, color='lightgreen')

    plt.xlabel('Models')
    plt.ylabel('Score')
    plt.title('Model Performance Comparison\n(Random Forest shows robust mean ± std across 10 iterations)')
    plt.xticks(x, models)
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Add value labels on bars
    for bar, score in zip(bars1, r2_scores):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                 f'{score:.3f}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, 'plot1_model_performance.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # 2. Top Feature Importance (Random Forest)
    print("Creating Plot 2: Robust Feature Importance...")
    plt.figure(figsize=(12, 8))
    feature_names = X_rf.columns
    importance_df = pd.DataFrame({
        'feature': feature_names, 
        'importance': robust_feature_importance,
        'std': feature_importance_std
    })
    importance_df = importance_df.sort_values('importance', ascending=True)

    bars = plt.barh(importance_df['feature'], importance_df['importance'], alpha=0.8, color='steelblue')
    plt.errorbar(importance_df['importance'], range(len(importance_df)), 
                xerr=importance_df['std'], fmt='none', color='red', capsize=5, linewidth=2)
    
    # Add value labels
    for i, (importance, std) in enumerate(zip(importance_df['importance'], importance_df['std'])):
        plt.text(importance + std + 0.01, i, f'{importance:.3f}±{std:.3f}', 
                va='center', fontsize=9, fontweight='bold')
    
    plt.xlabel('Feature Importance (Mean ± Std Dev)')
    plt.title('Robust Feature Importance Ranking\n(10 iterations with different random seeds)')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, 'plot2_feature_importance.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # 3. Random Forest: Actual vs Predicted (using robust metrics)
    print("Creating Plot 3: Random Forest Actual vs Predicted...")
    plt.figure(figsize=(10, 8))
    min_val = min(y_test_comp.min(), y_pred_rf.min())
    max_val = max(y_test_comp.max(), y_pred_rf.max())
    
    plt.scatter(y_test_comp, y_pred_rf, alpha=0.7, s=60, color='darkorange', edgecolors='black', linewidth=0.5)
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=3, label='Perfect Prediction')
    
    plt.xlabel('Actual Homicides per 100k')
    plt.ylabel('Predicted Homicides per 100k')
    plt.title(f'Random Forest: Actual vs Predicted\nRobust R² = {final_stats["R2_mean"]:.3f} ± {final_stats["R2_std"]:.3f} ({N_ITERATIONS} iterations)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add text box with robust metrics
    textstr = f'Robust R² = {final_stats["R2_mean"]:.3f} ± {final_stats["R2_std"]:.3f}\nRobust MAE = {final_stats["MAE_mean"]:.2f} ± {final_stats["MAE_std"]:.2f}\nRobust RMSE = {final_stats["RMSE_mean"]:.2f} ± {final_stats["RMSE_std"]:.2f}\n({N_ITERATIONS} iterations)'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, 'plot3_actual_vs_predicted.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # 4. Target Variable Distribution
    print("Creating Plot 4: Target Variable Distribution...")
    plt.figure(figsize=(10, 6))
    plt.hist(y_rf, bins=30, alpha=0.7, edgecolor='black', color='lightsteelblue')
    plt.axvline(y_rf.mean(), color='red', linestyle='--', linewidth=3, label=f'Mean = {y_rf.mean():.2f}')
    plt.axvline(y_rf.median(), color='green', linestyle='--', linewidth=3, label=f'Median = {y_rf.median():.2f}')
    
    plt.xlabel('Homicides per 100,000 inhabitants')
    plt.ylabel('Frequency')
    plt.title(f'Distribution of {TARGET_VARIABLE}\n(n = {len(y_rf)} observations)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add statistics text box
    stats_text = f'Min: {y_rf.min():.2f}\nMax: {y_rf.max():.2f}\nStd: {y_rf.std():.2f}\nSkewness: {y_rf.skew():.2f}'
    props = dict(boxstyle='round', facecolor='lightgray', alpha=0.8)
    plt.text(0.75, 0.95, stats_text, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, 'plot4_target_distribution.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # 5. Random Forest Residuals Plot (with robust context)
    print("Creating Plot 5: Random Forest Residuals...")
    plt.figure(figsize=(10, 6))
    residuals_rf = y_test_comp - y_pred_rf
    
    plt.scatter(y_pred_rf, residuals_rf, alpha=0.7, s=60, color='darkorange', edgecolors='black', linewidth=0.5)
    plt.axhline(y=0, color='red', linestyle='--', linewidth=3, label='Perfect Residuals (y=0)')
    
    plt.xlabel('Predicted Homicides per 100k')
    plt.ylabel('Residuals (Actual - Predicted)')
    plt.title(f'Random Forest: Residuals Plot\n(Robust Analysis: R² = {final_stats["R2_mean"]:.3f} ± {final_stats["R2_std"]:.3f})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add statistics about residuals with robust context
    residual_stats = f'Residual Statistics (this split):\nMean: {residuals_rf.mean():.3f}\nStd: {residuals_rf.std():.2f}\nRange: [{residuals_rf.min():.2f}, {residuals_rf.max():.2f}]\n\nRobust Performance ({N_ITERATIONS} iter):\nR² = {final_stats["R2_mean"]:.3f} ± {final_stats["R2_std"]:.3f}'
    props = dict(boxstyle='round', facecolor='lightcyan', alpha=0.8)
    plt.text(0.05, 0.95, residual_stats, transform=plt.gca().transAxes, fontsize=9,
             verticalalignment='top', bbox=props)

    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, 'plot5_residuals.png'), dpi=300, bbox_inches='tight')
    plt.show()

    print("\n✅ All 5 individual plots created successfully!")

    # Additional detailed plots
    print("\nGenerating additional detailed visualizations...")

    # Robust Feature Importance Detailed Plot
    plt.figure(figsize=(12, 8))
    importance_df_full = pd.DataFrame({
        'feature': feature_names, 
        'importance': robust_feature_importance,
        'std': feature_importance_std
    })
    importance_df_full = importance_df_full.sort_values('importance', ascending=True)

    bars = plt.barh(importance_df_full['feature'], importance_df_full['importance'])
    plt.errorbar(importance_df_full['importance'], range(len(importance_df_full)), 
                xerr=importance_df_full['std'], fmt='none', color='red', capsize=3)
    plt.xlabel('Feature Importance (Mean ± Std Dev)')
    plt.title('Robust Feature Importance Ranking (10 Iterations)')
    
    # Add values as text
    for i, (importance, std) in enumerate(zip(importance_df_full['importance'], importance_df_full['std'])):
        plt.text(importance + std + 0.01, i, f'{importance:.3f}±{std:.3f}', 
                va='center', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, 'feature_importance_robust_detailed.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # Cross-validation metrics detailed plot (Robust Analysis Results)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))

    # R² across iterations
    ax1.bar(range(1, N_ITERATIONS + 1), all_r2_means, alpha=0.7)
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('R² Score (Mean)')
    ax1.set_title('R² Score Across Iterations')
    ax1.set_ylim([min(all_r2_means) - 0.01, max(all_r2_means) + 0.01])
    for i, v in enumerate(all_r2_means):
        ax1.text(i + 1, v + 0.001, f'{v:.3f}', ha='center', va='bottom', fontsize=9)

    # MAE across iterations
    ax2.bar(range(1, N_ITERATIONS + 1), all_mae_means, alpha=0.7, color='orange')
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('MAE (Mean)')
    ax2.set_title('MAE Across Iterations')
    for i, v in enumerate(all_mae_means):
        ax2.text(i + 1, v + max(all_mae_means)*0.01, f'{v:.2f}', ha='center', va='bottom', fontsize=9)

    # RMSE across iterations
    ax3.bar(range(1, N_ITERATIONS + 1), all_rmse_means, alpha=0.7, color='green')
    ax3.set_xlabel('Iteration')
    ax3.set_ylabel('RMSE (Mean)')
    ax3.set_title('RMSE Across Iterations')
    for i, v in enumerate(all_rmse_means):
        ax3.text(i + 1, v + max(all_rmse_means)*0.01, f'{v:.2f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, 'cv_metrics_detailed.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # #### Part 5: Feature Importance Extraction and Analysis ####
    print("\n\n=========================================================")
    print("Part 5: Feature Importance Analysis")
    print("=========================================================")

    # Extract ROBUST feature importance from multiple iterations
    feature_names_list = X_rf.columns.tolist()

    # Create a comprehensive DataFrame with robust feature importance
    importance_analysis_df = pd.DataFrame({
        'Feature': feature_names_list,
        'Importance_Score': robust_feature_importance,
        'Importance_Std': feature_importance_std,
        'Importance_Percentage': (robust_feature_importance * 100).round(2),
        'Percentage_Std': (feature_importance_std * 100).round(2)
    })

    # Sort by importance (descending)
    importance_analysis_df = importance_analysis_df.sort_values('Importance_Score', ascending=False)

    # Add ranking
    importance_analysis_df['Rank'] = range(1, len(importance_analysis_df) + 1)

    # Reorder columns for better readability
    importance_analysis_df = importance_analysis_df[['Rank', 'Feature', 'Importance_Score', 'Importance_Std', 'Importance_Percentage', 'Percentage_Std']]

    # Display the complete feature importance ranking
    print("\n=== Complete Feature Importance Ranking ===")
    print(importance_analysis_df.to_string(index=False, float_format='%.4f'))

    # Display top 10 most important features
    print("\n=== Top 10 Most Important Features ===")
    top_10_features = importance_analysis_df.head(10)
    print(top_10_features.to_string(index=False, float_format='%.4f'))

    # Calculate cumulative importance
    importance_analysis_df['Cumulative_Percentage'] = importance_analysis_df['Importance_Percentage'].cumsum()

    # Find features that contribute to 80% of the total importance
    importance_80_pct = importance_analysis_df[importance_analysis_df['Cumulative_Percentage'] <= 80]
    print(f"\n=== Features Contributing to 80% of Total Importance ===")
    print(f"Number of features needed for 80% importance: {len(importance_80_pct)}")
    print(importance_80_pct[['Rank', 'Feature', 'Importance_Percentage', 'Cumulative_Percentage']].to_string(index=False, float_format='%.2f'))

    # Save robust feature importance to CSV
    csv_filename = os.path.join(script_dir, 'feature_importance_analysis.csv')
    importance_analysis_df.to_csv(csv_filename, index=False)
    print(f"\n✅ Feature importance data saved to: {csv_filename}")

    # Create a summary statistics table
    print("\n=== Feature Importance Summary Statistics ===")
    summary_stats = {
        'Total Features': len(importance_analysis_df),
        'Mean Importance': importance_analysis_df['Importance_Score'].mean(),
        'Std Importance': importance_analysis_df['Importance_Score'].std(),
        'Max Importance': importance_analysis_df['Importance_Score'].max(),
        'Min Importance': importance_analysis_df['Importance_Score'].min(),
        'Top Feature': importance_analysis_df.iloc[0]['Feature'],
        'Top Feature Importance': importance_analysis_df.iloc[0]['Importance_Score']
    }

    for key, value in summary_stats.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    # Identify features with very low importance (< 1% of total)
    low_importance_threshold = 0.01
    low_importance_features = importance_analysis_df[importance_analysis_df['Importance_Score'] < low_importance_threshold]

    if not low_importance_features.empty:
        print(f"\n=== Features with Very Low Importance (< {low_importance_threshold:.1%}) ===")
        print(f"Number of low-importance features: {len(low_importance_features)}")
        print(low_importance_features[['Rank', 'Feature', 'Importance_Percentage']].to_string(index=False, float_format='%.2f'))
    else:
        print(f"\n✅ No features have extremely low importance (< {low_importance_threshold:.1%})")

elif RUN_RANDOM_FOREST and load_from_saved:
    # Load saved results
    print("\n\n=========================================================")
    print("Part 2: Loading Saved Random Forest Results")
    print("=========================================================")
    
    final_stats = saved_data['final_stats']
    robust_feature_importance = saved_data['robust_feature_importance']
    feature_importance_std = saved_data['feature_importance_std']
    all_r2_means = saved_data['all_r2_means']
    all_mae_means = saved_data['all_mae_means']
    all_rmse_means = saved_data['all_rmse_means']
    all_feature_importances = saved_data['all_feature_importances']
    all_iterations_results = saved_data['all_iterations_results']
    X_rf = saved_data['X_rf']
    y_rf = saved_data['y_rf']
    N_ITERATIONS = saved_data['N_ITERATIONS']
    
    print("\n" + "="*80)
    print("🎯 LOADED ROBUST RANDOM FOREST RESULTS (From Saved File)")
    print("="*80)
    print(f"R² = {final_stats['R2_mean']:.3f} ± {final_stats['R2_std']:.3f} (range: {final_stats['R2_min']:.3f} - {final_stats['R2_max']:.3f})")
    print(f"MAE = {final_stats['MAE_mean']:.2f} ± {final_stats['MAE_std']:.2f} (range: {final_stats['MAE_min']:.2f} - {final_stats['MAE_max']:.2f})")
    print(f"RMSE = {final_stats['RMSE_mean']:.2f} ± {final_stats['RMSE_std']:.2f} (range: {final_stats['RMSE_min']:.2f} - {final_stats['RMSE_max']:.2f})")
    
    # Confidence intervals (95%)
    from scipy.stats import t
    n = len(all_r2_means)
    confidence_level = 0.95
    t_value = t.ppf((1 + confidence_level) / 2, n - 1)
    
    r2_margin = t_value * final_stats['R2_std'] / np.sqrt(n)
    mae_margin = t_value * final_stats['MAE_std'] / np.sqrt(n)
    rmse_margin = t_value * final_stats['RMSE_std'] / np.sqrt(n)
    
    print(f"\n📊 95% CONFIDENCE INTERVALS:")
    print(f"R²: [{final_stats['R2_mean'] - r2_margin:.3f}, {final_stats['R2_mean'] + r2_margin:.3f}]")
    print(f"MAE: [{final_stats['MAE_mean'] - mae_margin:.2f}, {final_stats['MAE_mean'] + mae_margin:.2f}]")
    print(f"RMSE: [{final_stats['RMSE_mean'] - rmse_margin:.2f}, {final_stats['RMSE_mean'] + rmse_margin:.2f}]")
    
    # Coefficient of Variation
    r2_cv = final_stats['R2_std'] / final_stats['R2_mean'] * 100
    mae_cv = final_stats['MAE_std'] / final_stats['MAE_mean'] * 100
    rmse_cv = final_stats['RMSE_std'] / final_stats['RMSE_mean'] * 100
    
    print(f"\n📈 COEFFICIENT OF VARIATION (stability assessment):")
    print(f"R² CV: {r2_cv:.1f}% ({'Low' if r2_cv < 5 else 'Medium' if r2_cv < 10 else 'High'} variability)")
    print(f"MAE CV: {mae_cv:.1f}% ({'Low' if mae_cv < 5 else 'Medium' if mae_cv < 10 else 'High'} variability)")
    print(f"RMSE CV: {rmse_cv:.1f}% ({'Low' if rmse_cv < 5 else 'Medium' if rmse_cv < 10 else 'High'} variability)")
    
    print("\n📊 ROBUST FEATURE IMPORTANCE RANKING:")
    feature_names = X_rf.columns
    for i, (name, importance, std) in enumerate(zip(feature_names, robust_feature_importance, feature_importance_std)):
        print(f"{i+1:2d}. {name:<25} {importance:.3f} ± {std:.3f} ({importance*100:.1f}% ± {std*100:.1f}%)")
    
    # For compatibility with original code, create summary_rf with robust values
    summary_rf = {
        'R2_mean': final_stats['R2_mean'], 'R2_std': final_stats['R2_std'],
        'MAE_mean': final_stats['MAE_mean'], 'MAE_std': final_stats['MAE_std'],
        'RMSE_mean': final_stats['RMSE_mean'], 'RMSE_std': final_stats['RMSE_std']
    }
    
    # Create results_rf for compatibility (using last iteration as representative)
    results_rf = all_iterations_results[-10:]  # Last 10 folds from final iteration

    # #### Part 3: Model Comparison Setup (using loaded data) ####
    print("\n\n=========================================================")
    print("Part 3: Model Comparison (Linear vs. Random Forest)")
    print("=========================================================")

    X_train_comp, X_test_comp, y_train_comp, y_test_comp = train_test_split(X_rf, y_rf, test_size=0.2, random_state=42)

    # --- Linear Regression ---
    lr_model = LinearRegression()
    lr_model.fit(X_train_comp, y_train_comp)
    y_pred_lr = lr_model.predict(X_test_comp)
    r2_lr = r2_score(y_test_comp, y_pred_lr)
    mae_lr = mean_absolute_error(y_test_comp, y_pred_lr)
    rmse_lr = root_mean_squared_error(y_test_comp, y_pred_lr)

    print("\n--- Linear Regression on Test Set ---")
    print(f"R2:   {r2_lr:.4f}")
    print(f"MAE:  {mae_lr:.2f}")
    print(f"RMSE: {rmse_lr:.2f}")

    # --- Random Forest (trained on the same split) ---
    rf_model_comp = RandomForestRegressor(n_estimators=100, min_samples_split=2, max_depth=20, random_state=42)
    rf_model_comp.fit(X_train_comp, y_train_comp)
    y_pred_rf = rf_model_comp.predict(X_test_comp)
    r2_rf = r2_score(y_test_comp, y_pred_rf)
    mae_rf = mean_absolute_error(y_test_comp, y_pred_rf)
    rmse_rf = root_mean_squared_error(y_test_comp, y_pred_rf)

    print("\n--- Random Forest on Test Set ---")
    print(f"R2:   {r2_rf:.4f}")
    print(f"MAE:  {mae_rf:.2f}")
    print(f"RMSE: {rmse_rf:.2f}")

else:
    print("\n\n⏩ Random Forest analysis SKIPPED (set RUN_RANDOM_FOREST = True to enable)")

print("\n\n" + "="*80)
print("🎯 ENHANCED PAMBOUKIAN ANALYSIS COMPLETED SUCCESSFULLY")
print("="*80)
if RUN_RANDOM_FOREST:
    print("✅ ROBUST ANALYSIS with 10 iterations completed!")
    print("\n📊 Clean Individual Plots saved as:")
    print("- plot1_model_performance.png (Linear vs Random Forest comparison)")
    print("- plot2_feature_importance.png (Robust feature importance with error bars)")
    print("- plot3_actual_vs_predicted.png (Random Forest predictions)")
    print("- plot4_target_distribution.png (Homicide rate distribution)")
    print("- plot5_residuals.png (Random Forest residuals analysis)")
    print("- feature_importance_robust_detailed.png (Detailed feature ranking)")
    print("- cv_metrics_detailed.png (Cross-validation performance)")
    print("\n📈 Data files saved as:")
    print("- feature_importance_analysis.csv (Robust feature importance)")
    print("- descriptive_statistics.xlsx (Key variables summary)")
    print("- model_comparison_matrix.xlsx (OLS comparison matrix)")
    print("\n🎯 KEY ENHANCEMENTS:")
    print("✅ Multiple iterations (10 different seeds)")
    print("✅ Uncertainty quantification (mean ± std)")
    print("✅ Confidence intervals (95%)")
    print("✅ Stability assessment (coefficient of variation)")
    print("✅ Clean, publication-ready individual plots")
else:
    print("To run Random Forest analysis and generate additional visualizations,")
    print("set RUN_RANDOM_FOREST = True at the top of the script.") 
print("="*80) 