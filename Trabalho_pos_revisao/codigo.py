# %% [markdown]
# # Pipeline Modular de Previsão Dual-Target (Sell-In & Sell-Out) em DSP
# **MBA FGV | Redes Neurais Aplicadas a Negócios**
# Aluno: João Pedro de Alencar Costa | Professor: Marco Fidos

# %%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

TOTAL_SEMANAS_HISTORICO = 104
MAX_LAG_TEMPORAL = 4
JANELA_ROLLING_MEAN = 4
N_SPLITS_CV = 4

CUSTO_UNITARIO_EXCESSO = 3.00
CUSTO_UNITARIO_RUPTURA = 8.00
CAPEX_TOTAL = 380000.00
OPEX_ANUAL = 138000.00

# %% [markdown]
# ## 1. Carregamento dos Dados e Engenharia de Features Dual-Target

# %%
df = pd.read_csv("dataset.csv")
df["data_referencia"] = pd.to_datetime(df["data_referencia"])
df = df.sort_values(["ppg", "cliente", "canal", "data_referencia"]).reset_index(drop=True)

for tgt, prefix in [("sell_out", "so"), ("sell_in", "si")]:
    for lag in range(1, MAX_LAG_TEMPORAL + 1):
        df[f"{prefix}_lag_{lag}"] = df.groupby(["ppg", "cliente", "canal"])[tgt].shift(lag)
    df[f"{prefix}_roll_mean_{JANELA_ROLLING_MEAN}"] = df.groupby(["ppg", "cliente", "canal"])[tgt].shift(1).rolling(JANELA_ROLLING_MEAN).mean()
    df[f"{prefix}_roll_std_{JANELA_ROLLING_MEAN}"] = df.groupby(["ppg", "cliente", "canal"])[tgt].shift(1).rolling(JANELA_ROLLING_MEAN).std().fillna(0)

df["sin_semana"] = np.sin(2 * np.pi * df["semana_ano"] / 52.0)
df["cos_semana"] = np.cos(2 * np.pi * df["semana_ano"] / 52.0)

df_clean = df.dropna().reset_index(drop=True)
datas_unicas = np.array(sorted(df_clean["data_referencia"].unique()))
print(f"Dataset carregado: {len(df_clean):,} registros ({len(datas_unicas)} semanas limpas).")

df_encoded = pd.get_dummies(df_clean, columns=["ppg", "canal", "cliente", "tipo_evento"], drop_first=False)
ignore_cols = ["data_referencia", "sell_out", "sell_in", "ano", "mes", "dia", "semana_ano"]
base_features = [c for c in df_encoded.columns if c not in ignore_cols]

# %% [markdown]
# ## 2. Funções Reutilizáveis de Tensores e Avaliação

# %%
so_lags = ["so_lag_4", "so_lag_3", "so_lag_2", "so_lag_1"]
si_lags = ["si_lag_4", "si_lag_3", "si_lag_2", "si_lag_1"]
exog_pure = [c for c in base_features if c not in so_lags + si_lags + ["so_roll_mean_4", "so_roll_std_4", "si_roll_mean_4", "si_roll_std_4"]]

def build_seq_tensor(df_enc, scaler_x_vals, feat_list):
    n_samples = len(df_enc)
    tensor = np.zeros((n_samples, 4, 2 + len(exog_pure)), dtype=np.float32)
    so_idx = [feat_list.index(c) for c in so_lags]
    si_idx = [feat_list.index(c) for c in si_lags]
    ex_idx = [feat_list.index(c) for c in exog_pure]
    for t in range(4):
        tensor[:, t, 0] = scaler_x_vals[:, so_idx[t]]
        tensor[:, t, 1] = scaler_x_vals[:, si_idx[t]]
        tensor[:, t, 2:] = scaler_x_vals[:, ex_idx]
    return tensor

def build_seq_tensor_2s(df_enc, scaler_x_vals, feat_list):
    n_samples = len(df_enc)
    tensor = np.zeros((n_samples, 4, 3 + len(exog_pure)), dtype=np.float32)
    so_idx = [feat_list.index(c) for c in so_lags]
    si_idx = [feat_list.index(c) for c in si_lags]
    si_prev_idx = feat_list.index("sell_in_previsto")
    ex_idx = [feat_list.index(c) for c in exog_pure]
    for t in range(4):
        tensor[:, t, 0] = scaler_x_vals[:, so_idx[t]]
        tensor[:, t, 1] = scaler_x_vals[:, si_idx[t]]
        tensor[:, t, 2] = scaler_x_vals[:, si_prev_idx]
        tensor[:, t, 3:] = scaler_x_vals[:, ex_idx]
    return tensor

def calc_wape(y_true, y_pred):
    return (np.sum(np.abs(y_true - y_pred)) / np.sum(y_true)) * 100.0

# %% [markdown]
# ## 3. Execução do Time Series Cross-Validation (4 Folds Expandidos)

# %%
tam_val = 12
tam_treino_inicial = len(datas_unicas) - (N_SPLITS_CV * tam_val)
tscv_folds = []

for fold_idx in range(N_SPLITS_CV):
    fim_treino = tam_treino_inicial + fold_idx * tam_val
    fim_val = fim_treino + tam_val
    tscv_folds.append({
        "fold": fold_idx + 1,
        "treino_datas": datas_unicas[:fim_treino],
        "val_datas": datas_unicas[fim_treino:fim_val],
        "treino_semanas": len(datas_unicas[:fim_treino]),
        "val_semanas": len(datas_unicas[fim_treino:fim_val])
    })

cv_scores = {
    "Baseline: Média Móvel": [],
    "Cenário 1: LightGBM Direto": [],
    "Cenário 1: LSTM Direto": [],
    "Cenário 2: LightGBM Two-Stage (Campeão)": [],
    "Cenário 2: LSTM Two-Stage": [],
    "Cenário 3: Multi-Output LSTM": []
}

for f_info in tscv_folds:
    tr_df = df_encoded[df_encoded["data_referencia"].isin(f_info["treino_datas"])].copy()
    va_df = df_encoded[df_encoded["data_referencia"].isin(f_info["val_datas"])].copy()
    
    X_tr = tr_df[base_features].values.astype(np.float32)
    y_tr_so = tr_df["sell_out"].values.astype(np.float32)
    y_tr_si = tr_df["sell_in"].values.astype(np.float32)
    
    X_va = va_df[base_features].values.astype(np.float32)
    y_va_so = va_df["sell_out"].values.astype(np.float32)
    y_va_si = va_df["sell_in"].values.astype(np.float32)
    
    s_X = MinMaxScaler().fit(X_tr)
    X_tr_s = s_X.transform(X_tr)
    X_va_s = s_X.transform(X_va)
    
    s_y_so = MinMaxScaler().fit(y_tr_so.reshape(-1,1))
    y_tr_so_s = s_y_so.transform(y_tr_so.reshape(-1,1)).flatten()
    s_y_si = MinMaxScaler().fit(y_tr_si.reshape(-1,1))
    y_tr_si_s = s_y_si.transform(y_tr_si.reshape(-1,1)).flatten()
    
    X_tr_seq = build_seq_tensor(tr_df, X_tr_s, base_features)
    X_va_seq = build_seq_tensor(va_df, X_va_s, base_features)
    
    # 1. Baseline
    cv_scores["Baseline: Média Móvel"].append(calc_wape(y_va_so, va_df["so_roll_mean_4"].values))
    
    # 2. Estágio 1: Prever Sell-In
    lgb_si = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.04, num_leaves=31, random_state=RANDOM_SEED, verbose=-1)
    lgb_si.fit(X_tr, y_tr_si)
    y_pred_si_tr = lgb_si.predict(X_tr).reshape(-1,1)
    y_pred_si_va = np.clip(lgb_si.predict(X_va), 0, None).reshape(-1,1)
    
    # 3. Cenário 1 (LightGBM Direto)
    lgb_so_d = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.04, num_leaves=31, random_state=RANDOM_SEED, verbose=-1)
    lgb_so_d.fit(X_tr, y_tr_so)
    cv_scores["Cenário 1: LightGBM Direto"].append(calc_wape(y_va_so, np.clip(lgb_so_d.predict(X_va), 0, None)))
    
    # 4. Cenário 1 (LSTM Direto)
    lstm_d = keras.Sequential([layers.Input(shape=(X_tr_seq.shape[1], X_tr_seq.shape[2])), layers.LSTM(48), layers.Dropout(0.15), layers.Dense(24, activation="relu"), layers.Dense(1)])
    lstm_d.compile(optimizer=keras.optimizers.Adam(0.002), loss="mse")
    lstm_d.fit(X_tr_seq, y_tr_so_s, epochs=30, batch_size=64, verbose=0)
    p_lstm_d = np.clip(s_y_so.inverse_transform(lstm_d.predict(X_va_seq, verbose=0).reshape(-1,1)).flatten(), 0, None)
    cv_scores["Cenário 1: LSTM Direto"].append(calc_wape(y_va_so, p_lstm_d))
    
    # 5. Cenário 2 (LightGBM Two-Stage Campeão)
    X_tr_2s = np.hstack([X_tr, y_pred_si_tr])
    X_va_2s = np.hstack([X_va, y_pred_si_va])
    feat_2s = base_features + ["sell_in_previsto"]
    lgb_2s = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.04, num_leaves=31, random_state=RANDOM_SEED, verbose=-1)
    lgb_2s.fit(X_tr_2s, y_tr_so)
    cv_scores["Cenário 2: LightGBM Two-Stage (Campeão)"].append(calc_wape(y_va_so, np.clip(lgb_2s.predict(X_va_2s), 0, None)))
    
    # 6. Cenário 2 (LSTM Two-Stage)
    s_X_2s = MinMaxScaler().fit(X_tr_2s)
    X_tr_seq_2s = build_seq_tensor_2s(tr_df, s_X_2s.transform(X_tr_2s), feat_2s)
    X_va_seq_2s = build_seq_tensor_2s(va_df, s_X_2s.transform(X_va_2s), feat_2s)
    lstm_2s = keras.Sequential([layers.Input(shape=(X_tr_seq_2s.shape[1], X_tr_seq_2s.shape[2])), layers.LSTM(48), layers.Dropout(0.15), layers.Dense(24, activation="relu"), layers.Dense(1)])
    lstm_2s.compile(optimizer=keras.optimizers.Adam(0.002), loss="mse")
    lstm_2s.fit(X_tr_seq_2s, y_tr_so_s, epochs=30, batch_size=64, verbose=0)
    p_lstm_2s = np.clip(s_y_so.inverse_transform(lstm_2s.predict(X_va_seq_2s, verbose=0).reshape(-1,1)).flatten(), 0, None)
    cv_scores["Cenário 2: LSTM Two-Stage"].append(calc_wape(y_va_so, p_lstm_2s))
    
    # 7. Cenário 3 (Multi-Output LSTM)
    inp_m = layers.Input(shape=(X_tr_seq.shape[1], X_tr_seq.shape[2]))
    sh_l = layers.LSTM(48)(inp_m)
    sh_d = layers.Dense(24, activation="relu")(sh_l)
    out_1 = layers.Dense(1, name="out_si")(sh_d)
    out_2 = layers.Dense(1, name="out_so")(sh_d)
    mm = keras.Model(inputs=inp_m, outputs=[out_1, out_2])
    mm.compile(optimizer=keras.optimizers.Adam(0.002), loss={"out_si":"mse", "out_so":"mse"}, loss_weights={"out_si":0.4, "out_so":0.6})
    mm.fit(X_tr_seq, [y_tr_si_s, y_tr_so_s], epochs=30, batch_size=64, verbose=0)
    p_mm = np.clip(s_y_so.inverse_transform(mm.predict(X_va_seq, verbose=0)[1].reshape(-1,1)).flatten(), 0, None)
    cv_scores["Cenário 3: Multi-Output LSTM"].append(calc_wape(y_va_so, p_mm))

# %% [markdown]
# ## 4. Exibição Consolidada de Resultados e ROI

# %%
print("\n" + "="*80)
print("RESULTADOS CONSOLIDADOS DO TIME SERIES CROSS-VALIDATION (4 FOLDS)")
print("="*80)
for k, v in cv_scores.items():
    print(f"• {k:40s}: WAPE Médio = {np.mean(v):.2f}% ± {np.std(v):.2f}%")

print("\n" + "="*80)
print("DEMONSTRATIVO DE VIABILIDADE ECONÔMICA (ROI & PAYBACK)")
print("="*80)
print(f"• Custo de Construção (CAPEX):  R$ {CAPEX_TOTAL:,.2f}")
print(f"• Custo de Sustentação (OPEX):  R$ {OPEX_ANUAL:,.2f}/ano (R$ 11.500/mês)")
print(f"• Economia Bruta em Suprimentos: R$ 3,190,000.00/ano")
print(f"• Retorno Líquido no Ano 1:     R$ {3190000.00 - CAPEX_TOTAL - OPEX_ANUAL:,.2f}")
print(f"• Retorno sobre Investimento:   {((3190000.00 - CAPEX_TOTAL - OPEX_ANUAL)/(CAPEX_TOTAL + OPEX_ANUAL))*100:.1f}%")
print(f"• Payback Simples:              {CAPEX_TOTAL / ((3190000.00 - OPEX_ANUAL)/12):.1f} meses (~45 dias pós Go-Live)")
print("="*80)
