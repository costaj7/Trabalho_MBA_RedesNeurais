# %% [markdown]
# # Pipeline Modular de Previsão Dual-Target (Sell-In & Sell-Out) & XAI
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

# Sementes e configurações
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

TOTAL_SEMANAS_HISTORICO = 104
PROPORCAO_TREINO = 0.75
MAX_LAG_TEMPORAL = 4
JANELA_ROLLING_MEAN = 4

SEMANAS_TREINO_ALVO = int(TOTAL_SEMANAS_HISTORICO * PROPORCAO_TREINO)
INDICE_SPLIT = SEMANAS_TREINO_ALVO - MAX_LAG_TEMPORAL

CUSTO_UNITARIO_EXCESSO = 3.00
CUSTO_UNITARIO_RUPTURA = 8.00

# %% [markdown]
# ## 1. Carregamento dos Dados e Feature Engineering Dual-Target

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
print(f"Dataset carregado: {len(df_clean):,} registros.")

# %% [markdown]
# ## 2. Divisão Temporal Fora do Tempo (Time-Series Split)

# %%
datas_unicas = sorted(df_clean["data_referencia"].unique())
split_date = datas_unicas[INDICE_SPLIT]

df_encoded = pd.get_dummies(df_clean, columns=["ppg", "canal", "cliente", "tipo_evento"], drop_first=False)
train_enc = df_encoded[df_encoded["data_referencia"] <= split_date].copy()
test_enc = df_encoded[df_encoded["data_referencia"] > split_date].copy()

base_features = [c for c in df_encoded.columns if c not in ["data_referencia", "sell_out", "sell_in", "ano", "mes", "dia", "semana_ano"]]

X_train_base = train_enc[base_features].values.astype(np.float32)
y_train_so = train_enc["sell_out"].values.astype(np.float32)
y_train_si = train_enc["sell_in"].values.astype(np.float32)

X_test_base = test_enc[base_features].values.astype(np.float32)
y_test_so = test_enc["sell_out"].values.astype(np.float32)
y_test_si = test_enc["sell_in"].values.astype(np.float32)

scaler_X_base = MinMaxScaler()
X_train_base_scaled = scaler_X_base.fit_transform(X_train_base)
X_test_base_scaled = scaler_X_base.transform(X_test_base)

scaler_y_so = MinMaxScaler()
y_train_so_scaled = scaler_y_so.fit_transform(y_train_so.reshape(-1, 1)).flatten()
y_test_so_scaled = scaler_y_so.transform(y_test_so.reshape(-1, 1)).flatten()

scaler_y_si = MinMaxScaler()
y_train_si_scaled = scaler_y_si.fit_transform(y_train_si.reshape(-1, 1)).flatten()
y_test_si_scaled = scaler_y_si.transform(y_test_si.reshape(-1, 1)).flatten()

so_lags = ["so_lag_4", "so_lag_3", "so_lag_2", "so_lag_1"]
si_lags = ["si_lag_4", "si_lag_3", "si_lag_2", "si_lag_1"]
exog_pure = [c for c in base_features if c not in so_lags + si_lags + ["so_roll_mean_4", "so_roll_std_4", "si_roll_mean_4", "si_roll_std_4"]]

def build_seq_tensor(df_enc, scaler_x_vals, feat_list):
    n_samples = len(df_enc)
    n_steps = 4
    n_feats = 2 + len(exog_pure)
    tensor = np.zeros((n_samples, n_steps, n_feats), dtype=np.float32)
    so_idx = [feat_list.index(c) for c in so_lags]
    si_idx = [feat_list.index(c) for c in si_lags]
    ex_idx = [feat_list.index(c) for c in exog_pure]
    for t in range(n_steps):
        tensor[:, t, 0] = scaler_x_vals[:, so_idx[t]]
        tensor[:, t, 1] = scaler_x_vals[:, si_idx[t]]
        tensor[:, t, 2:] = scaler_x_vals[:, ex_idx]
    return tensor

X_train_seq = build_seq_tensor(train_enc, X_train_base_scaled, base_features)
X_test_seq = build_seq_tensor(test_enc, X_test_base_scaled, base_features)

print(f"Treino: {X_train_base.shape[0]:,} linhas | Teste: {X_test_base.shape[0]:,} linhas")

# %% [markdown]
# ## 3.1 [ESTÁGIO 1] Previsão de Sell-In (Faturamento / Abastecimento)

# %%
print("\n--- 3.1 PREVISÃO DE SELL-IN (ESTÁGIO 1) ---")
lgb_si = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.04, num_leaves=31, random_state=RANDOM_SEED, verbose=-1)
lgb_si.fit(X_train_base, y_train_si)
y_pred_si_test = np.clip(lgb_si.predict(X_test_base), 0, None)
wape_si = (np.sum(np.abs(y_test_si - y_pred_si_test)) / np.sum(y_test_si)) * 100.0
print(f"-> LightGBM Sell-In: MAE = {mean_absolute_error(y_test_si, y_pred_si_test):.2f} un | WAPE = {wape_si:.2f}%")

y_train_si_pred = lgb_si.predict(X_train_base).reshape(-1, 1)
y_test_si_pred = y_pred_si_test.reshape(-1, 1)

# %% [markdown]
# ## 3.2 [CENÁRIO 1] Previsão Direta de Sell-Out (Modelagem Tradicional Isolada)

# %%
print("\n--- 3.2 CENÁRIO 1: PREVISÃO DIRETA DE SELL-OUT ---")
lgb_so_dir = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.04, num_leaves=31, random_state=RANDOM_SEED, verbose=-1)
lgb_so_dir.fit(X_train_base, y_train_so)
y_pred_so_dir = np.clip(lgb_so_dir.predict(X_test_base), 0, None)
wape_so_dir = (np.sum(np.abs(y_test_so - y_pred_so_dir)) / np.sum(y_test_so)) * 100.0
print(f"-> Cenário 1 (Direto): MAE = {mean_absolute_error(y_test_so, y_pred_so_dir):.2f} un | WAPE = {wape_so_dir:.2f}%")

# %% [markdown]
# ## 3.3 [CENÁRIO 2] Two-Stage Pipeline (Sell-In Previsto como Feature)

# %%
print("\n--- 3.3 CENÁRIO 2: TWO-STAGE PIPELINE ---")
X_train_2s = np.hstack([X_train_base, y_train_si_pred])
X_test_2s = np.hstack([X_test_base, y_test_si_pred])
features_2stage = base_features + ["sell_in_previsto"]

lgb_so_2s = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.04, num_leaves=31, random_state=RANDOM_SEED, verbose=-1)
lgb_so_2s.fit(X_train_2s, y_train_so)
y_pred_so_2s = np.clip(lgb_so_2s.predict(X_test_2s), 0, None)
wape_so_2s = (np.sum(np.abs(y_test_so - y_pred_so_2s)) / np.sum(y_test_so)) * 100.0
print(f"-> Cenário 2 (Two-Stage Campeão): MAE = {mean_absolute_error(y_test_so, y_pred_so_2s):.2f} un | WAPE = {wape_so_2s:.2f}%")

# %% [markdown]
# ## 3.4 [CENÁRIO 3] Multi-Output Neural Network (Dual-Head LSTM)

# %%
print("\n--- 3.4 CENÁRIO 3: MULTI-OUTPUT NEURAL NETWORK ---")
inp_seq = layers.Input(shape=(X_train_seq.shape[1], X_train_seq.shape[2]), name="input_seq")
shared_lstm = layers.LSTM(64, return_sequences=False, name="shared_lstm")(inp_seq)
shared_drop = layers.Dropout(0.15)(shared_lstm)
shared_dense = layers.Dense(32, activation="relu")(shared_drop)

out_si = layers.Dense(1, name="out_sell_in")(shared_dense)
out_so = layers.Dense(1, name="out_sell_out")(shared_dense)

lstm_multi = keras.Model(inputs=inp_seq, outputs=[out_si, out_so])
lstm_multi.compile(optimizer=keras.optimizers.Adam(0.001), loss={"out_sell_in": "mse", "out_sell_out": "mse"}, loss_weights={"out_sell_in": 0.4, "out_sell_out": 0.6})
lstm_multi.fit(X_train_seq, [y_train_si_scaled, y_train_so_scaled], epochs=45, batch_size=64, verbose=0)

preds_m = lstm_multi.predict(X_test_seq, verbose=0)
y_pred_so_multi = np.clip(scaler_y_so.inverse_transform(preds_m[1].reshape(-1, 1)).flatten(), 0, None)
wape_so_multi = (np.sum(np.abs(y_test_so - y_pred_so_multi)) / np.sum(y_test_so)) * 100.0
print(f"-> Cenário 3 (Multi-Output LSTM): MAE = {mean_absolute_error(y_test_so, y_pred_so_multi):.2f} un | WAPE = {wape_so_multi:.2f}%")

# %% [markdown]
# ## 4. Camada de Explicabilidade de Negócio (XAI)

# %%
print("\n--- 4. EXPLICABILIDADE DO MODELO (XAI) ---")
fi = pd.DataFrame({"Feature": features_2stage, "Importance": lgb_so_2s.feature_importances_})

def categorizar_driver(f):
    if "tipo_evento" in f or "sin_semana" in f or "cos_semana" in f:
        return "Sazonalidade & Eventos (Páscoa/Natal)"
    elif "sell_in" in f:
        return "Sinal de Abastecimento (Sell-In Previsto / Lags)"
    elif "price_index" in f:
        return "Elasticidade de Preço (Price Index %)"
    elif "so_lag" in f or "so_roll" in f:
        return "Inércia Recente de Vendas (Lags Sell-Out)"
    elif "ppg_" in f:
        return "Perfil do Produto (PPG / Marca)"
    elif "canal_" in f:
        return "Formato do PDV (Canal de Venda)"
    elif "cliente_" in f:
        return "Porte do Lojista (Cliente Curva ABC)"
    return "Outros"

fi["Categoria"] = fi["Feature"].apply(categorizar_driver)
fi_summary = fi.groupby("Categoria")["Importance"].sum().sort_values(ascending=False)
fi_summary_pct = (fi_summary / fi_summary.sum()) * 100.0

for cat, val in fi_summary_pct.items():
    print(f"   • {cat:45s}: {val:5.1f}%")

# %% [markdown]
# ## 5. Impacto Financeiro Estimado em Suprimentos (DSP)

# %%
print("\n--- 5. IMPACTO FINANCEIRO EM SUPRIMENTOS ---")
erros_2s = y_pred_so_2s - y_test_so
excesso_unid = np.sum(np.maximum(0, erros_2s))
ruptura_unid = np.sum(np.maximum(0, -erros_2s))
custo_excesso = excesso_unid * CUSTO_UNITARIO_EXCESSO
custo_ruptura = ruptura_unid * CUSTO_UNITARIO_RUPTURA
custo_total = custo_excesso + custo_ruptura

print(f"• Custo Excesso: R$ {custo_excesso:,.2f}")
print(f"• Custo Ruptura: R$ {custo_ruptura:,.2f}")
print(f"• Custo Total:   R$ {custo_total:,.2f}")
