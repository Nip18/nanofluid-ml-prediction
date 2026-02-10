# main_separate_models_report_fixed.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")
sns.set(style="whitegrid")

OUT_DIR = "."
os.makedirs(OUT_DIR, exist_ok=True)

USE_PER_ROW_L = False            # set True if you have a per-row L column (meters)
L_COL_NAME = "characteristic_length_m"
CONSTANT_L_M = 0.01             # default 1 cm

def save_fig(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=220, bbox_inches='tight')
    print("Saved figure:", path)

def print_metrics(name, y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    print(f"{name} -> R²: {r2:.4f} | RMSE: {rmse:.4f} | MAE: {mae:.4f}")
    return {'model': name, 'r2': r2, 'rmse': rmse, 'mae': mae}

# loading the dataset
INPUT = "nanofluid_dataset.csv"
if not os.path.exists(INPUT):
    raise SystemExit(f"{INPUT} not found in current folder.")
df_raw = pd.read_csv(INPUT)
print("Loaded:", INPUT)
print("Original columns:", df_raw.columns.tolist())

# normalize column names (for detection)
# keep original df for later, but create a normalized mapping
cols_orig = df_raw.columns.tolist()
cols_norm = [c.strip().lower().replace(' ', '').replace('-', '').replace('(', '').replace(')', '') for c in cols_orig]
col_map = dict(zip(cols_norm, cols_orig))  # mapping normalized -> original

def find_column_by_keywords(keywords):
    for kw in keywords:
        kwn = kw.lower().replace(' ', '').replace('-', '')
        for norm, orig in col_map.items():
            if kwn in norm:
                return orig
    return None

# detect HTC and k and nu
htc_col = find_column_by_keywords(['heat_transfer_coefficient', 'heattransfercoefficient', 'htc', 'heattransfer'])
k_col = find_column_by_keywords(['thermal_conductivity', 'thermalconductivity', 'k_w_mk', 'k'])
nu_col = find_column_by_keywords(['nusselt', 'nusseltnumber', '_nu', 'nu'])

print("Auto-detected columns -> HTC:", htc_col, "| k:", k_col, "| nu:", nu_col)

# work on a copy and normalize headers to simpler names for processing
df = df_raw.copy()
df.columns = [c.strip().lower().replace(' ', '_') for c in df_raw.columns]

# compute Nu if missing (try per-row L or fallback to constant) 
if nu_col is None:
    print("Nu not found. Attempting to compute nusselt_computed = h * L / k ...")
    # locate normalized names
    # find normalized h and k column names in df (after we replaced headers)
    def find_norm_col(possible_keywords):
        for kw in possible_keywords:
            for c in df.columns:
                if kw in c:
                    return c
        return None

    h_norm = find_norm_col(['heat_transfer_coefficient', 'heat_transfer', 'htc', 'heattransfer'])
    k_norm = find_norm_col(['thermal_conductivity', 'thermalconductivity', 'k_w_mk', 'k'])
    L_norm = None
    if USE_PER_ROW_L:
        # allow exact name or fuzzy search
        if L_COL_NAME in df.columns:
            L_norm = L_COL_NAME
        else:
            L_norm = find_norm_col(['characteristic_length', 'hydraulic_diameter', 'diameter', 'length', 'char_length'])
    # check existence
    if h_norm is None or k_norm is None:
        print("ERROR: Cannot compute Nu because HTC or k column not found after normalization.")
    else:
        # coerce numeric
        df[h_norm] = pd.to_numeric(df[h_norm], errors='coerce')
        df[k_norm] = pd.to_numeric(df[k_norm], errors='coerce')
        if L_norm:
            df[L_norm] = pd.to_numeric(df[L_norm], errors='coerce')
        # mask for rows available
        if L_norm:
            mask = df[h_norm].notna() & df[k_norm].notna() & df[L_norm].notna()
        else:
            mask = df[h_norm].notna() & df[k_norm].notna()
        print("Rows available to compute Nu:", mask.sum(), "of", len(df))
        if mask.sum() > 0:
            if L_norm:
                df.loc[mask, 'nusselt_computed'] = (df.loc[mask, h_norm] * df.loc[mask, L_norm]) / df.loc[mask, k_norm]
                print("Computed 'nusselt_computed' using per-row L column:", L_norm)
            else:
                Lval = float(CONSTANT_L_M)
                df.loc[mask, 'nusselt_computed'] = (df.loc[mask, h_norm] * Lval) / df.loc[mask, k_norm]
                print(f"Computed 'nusselt_computed' using constant L = {Lval} m for available rows.")
            nu_col = 'nusselt_computed'
        else:
            print("No rows to compute Nu. Nu modeling will be skipped.")
else:
    # normalize nu_col name to lower form present in df
    # find matching normalized column
    nu_candidates = [c for c in df.columns if 'nusselt' in c or c == 'nu']
    if nu_candidates:
        nu_col = nu_candidates[0]
    print("Found existing Nu column in normalized df as:", nu_col)

# EDA: histograms and correlation 
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if len(numeric_cols) > 0:
    cols_to_plot = numeric_cols[:6]
    fig = plt.figure(figsize=(12,8))
    for i, col in enumerate(cols_to_plot, 1):
        ax = fig.add_subplot(2,3,i)
        sns.histplot(df[col].dropna(), kde=True, ax=ax)
        ax.set_title(col)
    plt.tight_layout()
    save_fig(fig, "eda_histograms_top6.png")
    plt.close(fig)

if len(numeric_cols) > 1:
    corr = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(10,8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation matrix (numeric features)")
    save_fig(fig, "correlation_heatmap.png")
    plt.close(fig)

# preprocessing: encode categorical & impute 
df_proc = df.copy()
cat_cols = df_proc.select_dtypes(include=['object']).columns.tolist()
le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    df_proc[col] = le.fit_transform(df_proc[col].astype(str))
    le_dict[col] = le
print("Categorical columns encoded:", cat_cols)

# drop rows lacking HTC
htc_norm = next((c for c in df_proc.columns if 'heat_transfer' in c or 'htc' in c), None)
if htc_norm is None:
    raise SystemExit("HTC column not found. Add HTC column and re-run.")
df_proc = df_proc.dropna(subset=[htc_norm])

# prepare df_nu if available
df_nu = None
if nu_col and nu_col in df_proc.columns:
    df_nu = df_proc.dropna(subset=[nu_col]).copy()

# fill numeric NaNs with mean
num_cols_proc = df_proc.select_dtypes(include=[np.number]).columns.tolist()
df_proc[num_cols_proc] = df_proc[num_cols_proc].fillna(df_proc[num_cols_proc].mean())
if df_nu is not None:
    df_nu[num_cols_proc] = df_nu[num_cols_proc].fillna(df_nu[num_cols_proc].mean())

# prepare features X and y for HTC
# remove HTC target AND remove the computed Nusselt column to avoid data leakage
X_htc = df_proc.drop(columns=[htc_norm, 'nusselt_computed']).copy()
y_htc = df_proc[htc_norm].copy()
feature_columns = X_htc.columns.tolist()
print("Feature columns (HTC):", feature_columns)
print("HTC samples:", len(y_htc))

# scale features (HTC)
scaler_htc = StandardScaler()
X_htc_scaled = scaler_htc.fit_transform(X_htc)
joblib.dump(scaler_htc, os.path.join(OUT_DIR, "scaler_htc.joblib"))

# train/test split
Xh_train, Xh_test, yh_train, yh_test = train_test_split(X_htc_scaled, y_htc, test_size=0.2, random_state=42)
print("HTC train/test sizes:", Xh_train.shape, Xh_test.shape)

# HTC models (RF + XGBoost)
rf_htc = RandomForestRegressor(n_estimators=200, random_state=42)
rf_htc.fit(Xh_train, yh_train)
yh_pred_rf = rf_htc.predict(Xh_test)

xg_htc = xgb.XGBRegressor(n_estimators=300, learning_rate=0.1, random_state=42, verbosity=0)
xg_htc.fit(Xh_train, yh_train)
yh_pred_xg = xg_htc.predict(Xh_test)

# cross-val scores
cv = KFold(n_splits=5, shuffle=True, random_state=42)
rf_cv_scores = cross_val_score(rf_htc, Xh_train, yh_train, scoring='r2', cv=cv)
xg_cv_scores = cross_val_score(xg_htc, Xh_train, yh_train, scoring='r2', cv=cv)
pd.DataFrame({"model": ["rf_htc"]*len(rf_cv_scores) + ["xg_htc"]*len(xg_cv_scores),
              "fold_r2": np.concatenate([rf_cv_scores, xg_cv_scores])}).to_csv(os.path.join(OUT_DIR, "cv_scores_htc.csv"), index=False)

# metrics table
results = []
results.append(print_metrics("RF (HTC)", yh_test, yh_pred_rf))
results.append(print_metrics("XGBoost (HTC)", yh_test, yh_pred_xg))
pd.DataFrame(results).to_csv(os.path.join(OUT_DIR, "metrics_htc.csv"), index=False)

# parity plot HTC
fig, ax = plt.subplots(figsize=(6,6))
ax.scatter(yh_test, yh_pred_rf, alpha=0.6, label='RF pred')
ax.scatter(yh_test, yh_pred_xg, alpha=0.6, marker='x', label='XGBoost pred')
mn, mx = min(yh_test.min(), yh_pred_rf.min(), yh_pred_xg.min()), max(yh_test.max(), yh_pred_rf.max(), yh_pred_xg.max())
ax.plot([mn, mx], [mn, mx], 'r--', label='Ideal')
m_rf, b_rf = np.polyfit(yh_test, yh_pred_rf, 1)
ax.plot(np.linspace(mn, mx, 10), m_rf*np.linspace(mn, mx, 10)+b_rf, color='blue', linestyle=':', label='RF fit')
m_xg, b_xg = np.polyfit(yh_test, yh_pred_xg, 1)
ax.plot(np.linspace(mn, mx, 10), m_xg*np.linspace(mn, mx, 10)+b_xg, color='green', linestyle=':', label='XGBoost fit')
ax.set_xlabel("Actual HTC"); ax.set_ylabel("Predicted HTC"); ax.set_title("Parity Plot - HTC"); ax.legend()
save_fig(fig, "parity_htc.png"); plt.close(fig)

# residual hist HTC
res_rf = yh_test - yh_pred_rf
res_xg = yh_test - yh_pred_xg
fig, ax = plt.subplots(figsize=(6,4))
sns.histplot(res_rf, kde=True, label='RF residuals', ax=ax)
sns.histplot(res_xg, kde=True, label='XGBoost residuals', ax=ax)
ax.set_title("Residuals Distribution - HTC")
ax.legend()
save_fig(fig, "residuals_hist_htc.png"); plt.close(fig)

# permutation importance HTC
perm = permutation_importance(rf_htc, Xh_test, yh_test, n_repeats=20, random_state=42, n_jobs=-1)
perm_df = pd.DataFrame({'feature': feature_columns, 'importance_mean': perm.importances_mean, 'importance_std': perm.importances_std})
perm_df = perm_df.sort_values('importance_mean', ascending=False)
perm_df.to_csv(os.path.join(OUT_DIR, "permutation_importance_htc.csv"), index=False)
fig, ax = plt.subplots(figsize=(8,6)); sns.barplot(data=perm_df.head(12), x='importance_mean', y='feature', ax=ax); ax.set_title("Permutation Importance - HTC"); save_fig(fig, "perm_importance_htc.png"); plt.close(fig)

# partial dependence HTC (top3)
top3 = perm_df['feature'].head(3).tolist()
try:
    fig, ax = plt.subplots(figsize=(8, 4*len(top3)))
    PartialDependenceDisplay.from_estimator(rf_htc, Xh_train, features=top3, feature_names=feature_columns, ax=fig.axes)
    save_fig(fig, "partial_dependence_htc_top3.png"); plt.close(fig)
except Exception as e:
    print("Partial dependence failed:", e)

# save HTC models & preds
joblib.dump(rf_htc, os.path.join(OUT_DIR, "rf_htc_model.joblib"))
joblib.dump(xg_htc, os.path.join(OUT_DIR, "xg_htc_model.joblib"))
pd.DataFrame({'actual_htc': yh_test.values, 'pred_rf_htc': yh_pred_rf, 'pred_xg_htc': yh_pred_xg}).to_csv(os.path.join(OUT_DIR, "predictions_htc.csv"), index=False)
print("Saved HTC outputs.")

# Nu modelling
if nu_col and nu_col in df_proc.columns:
    print("Starting Nu modelling using column:", nu_col)
    df_nu = df_proc.dropna(subset=[nu_col]).copy()
    # ensure features alignment with HTC feature_columns
    X_nu = df_nu.reindex(columns=feature_columns, fill_value=np.nan).copy()
    # fill any NaNs by using column means (prefer df_nu mean then df_proc mean)
    for c in X_nu.columns:
        if X_nu[c].isna().any():
            if c in df_nu.columns:
                X_nu[c] = X_nu[c].fillna(df_nu[c].mean())
            elif c in df_proc.columns:
                X_nu[c] = X_nu[c].fillna(df_proc[c].mean())
            else:
                X_nu[c] = X_nu[c].fillna(0.0)
    y_nu = df_nu[nu_col].copy()
    print("Nu samples:", len(y_nu))

    # scale using HTC scaler for consistency
    X_nu_scaled = scaler_htc.transform(X_nu)
    joblib.dump(scaler_htc, os.path.join(OUT_DIR, "scaler_nu_used.joblib"))

    Xn_train, Xn_test, yn_train, yn_test = train_test_split(X_nu_scaled, y_nu, test_size=0.2, random_state=42)

    rf_nu = RandomForestRegressor(n_estimators=200, random_state=42)
    rf_nu.fit(Xn_train, yn_train)
    yn_pred_rf = rf_nu.predict(Xn_test)

    xg_nu = xgb.XGBRegressor(n_estimators=300, learning_rate=0.1, random_state=42, verbosity=0)
    xg_nu.fit(Xn_train, yn_train)
    yn_pred_xg = xg_nu.predict(Xn_test)

    # cv scores
    rf_nu_cv = cross_val_score(rf_nu, Xn_train, yn_train, scoring='r2', cv=cv)
    xg_nu_cv = cross_val_score(xg_nu, Xn_train, yn_train, scoring='r2', cv=cv)
    pd.DataFrame({'rf_nu_cv': rf_nu_cv, 'xg_nu_cv': xg_nu_cv}).to_csv(os.path.join(OUT_DIR, "cv_scores_nu.csv"), index=False)

    # metrics
    res_nu = []
    res_nu.append(print_metrics("RF (Nu)", yn_test, yn_pred_rf))
    res_nu.append(print_metrics("XGBoost (Nu)", yn_test, yn_pred_xg))
    pd.DataFrame(res_nu).to_csv(os.path.join(OUT_DIR, "metrics_nu.csv"), index=False)

    # parity & residuals Nu
    fig, ax = plt.subplots(figsize=(6,6))
    ax.scatter(yn_test, yn_pred_rf, alpha=0.6, label='RF pred')
    ax.scatter(yn_test, yn_pred_xg, alpha=0.6, marker='x', label='XGBoost pred')
    mn, mx = min(yn_test.min(), yn_pred_rf.min(), yn_pred_xg.min()), max(yn_test.max(), yn_pred_rf.max(), yn_pred_xg.max())
    ax.plot([mn, mx], [mn, mx], 'r--', label='Ideal')
    ax.set_xlabel("Actual Nu"); ax.set_ylabel("Predicted Nu"); ax.set_title("Parity Plot - Nu"); ax.legend()
    save_fig(fig, "parity_nu.png"); plt.close(fig)

    res_rf_nu = yn_test - yn_pred_rf
    res_xg_nu = yn_test - yn_pred_xg
    fig, ax = plt.subplots(figsize=(6,4))
    sns.histplot(res_rf_nu, kde=True, label='RF residuals', ax=ax)
    sns.histplot(res_xg_nu, kde=True, label='XGBoost residuals', ax=ax)
    ax.set_title("Residuals Distribution - Nu")
    ax.legend()
    save_fig(fig, "residuals_hist_nu.png"); plt.close(fig)

    # permutation importance Nu
    perm_nu = permutation_importance(rf_nu, Xn_test, yn_test, n_repeats=20, random_state=42, n_jobs=-1)
    perm_nu_df = pd.DataFrame({'feature': feature_columns, 'importance_mean': perm_nu.importances_mean, 'importance_std': perm_nu.importances_std})
    perm_nu_df = perm_nu_df.sort_values('importance_mean', ascending=False)
    perm_nu_df.to_csv(os.path.join(OUT_DIR, "permutation_importance_nu.csv"), index=False)
    fig, ax = plt.subplots(figsize=(8,6)); sns.barplot(data=perm_nu_df.head(12), x='importance_mean', y='feature', ax=ax); ax.set_title("Permutation Importance - Nu"); save_fig(fig, "perm_importance_nu.png"); plt.close(fig)

    # partial dependence Nu
    top3_nu = perm_nu_df['feature'].head(3).tolist()
    try:
        fig, ax = plt.subplots(figsize=(8, 4*len(top3_nu)))
        PartialDependenceDisplay.from_estimator(rf_nu, Xn_train, features=top3_nu, feature_names=feature_columns, ax=fig.axes)
        save_fig(fig, "partial_dependence_nu_top3.png"); plt.close(fig)
    except Exception as e:
        print("Partial dependence Nu failed:", e)

    # save models and preds
    joblib.dump(rf_nu, os.path.join(OUT_DIR, "rf_nu_model.joblib"))
    joblib.dump(xg_nu, os.path.join(OUT_DIR, "xg_nu_model.joblib"))
    pd.DataFrame({'actual_nu': yn_test.values, 'pred_rf_nu': yn_pred_rf, 'pred_xg_nu': yn_pred_xg}).to_csv(os.path.join(OUT_DIR, "predictions_nu.csv"), index=False)
    print("Saved Nu outputs.")
else:
    print("Nu modeling skipped (no nusselt_computed or Nu column available).")

print("All done. Outputs saved in", OUT_DIR)
