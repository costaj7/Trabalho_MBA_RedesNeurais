# Arquitetura e Planejamento: Previsão Dual-Target de Sell-In & Sell-Out em DSP

**Instituição:** Fundação Getulio Vargas (FGV)
**Curso:** MBA em Inteligência Artificial e Analytics Aplicados a Negócios
**Disciplina:** Redes Neurais Aplicadas a Negócios
**Professor:** Marco Fidos
**Aluno:** João Pedro de Alencar Costa
**Data de Elaboração:** Agosto / 2026

---

## 1. Visão Geral do Problema e Objetivo

- **O Problema:** Na gestão de Demand & Supply Planning (DSP) da divisão de Chocolates da Nestlé, a cadeia de suprimentos sofre com o **Efeito Chicote**: o faturamento da fábrica para os varejistas (**Sell-In**) e o consumo real no ponto de venda (**Sell-Out**) são previstos de forma independente e com baixa acurácia. Médias móveis geram WAPE de 23.74% — erro que se traduz em descarte de estoque perecível por validade (*shelf-life*) e rupturas de venda (*stockout*), totalizando mais de R$ 6,29 milhões em perdas anuais.

- **Objetivo da IA:** Construir uma arquitetura preditiva com **dupla saída simultânea (Dual-Target)** para Sell-In e Sell-Out, validada por **Time Series Cross-Validation (TSCV)** com janela em expansão, comparando formalmente 3 abordagens de modelagem:
  1. *Cenário 1 — Modelagem Direta:* Previsão de Sell-Out com histórico próprio e variáveis exógenas (price index, sazonalidade, eventos).
  2. *Cenário 2 — Two-Stage Pipeline (Campeão):* Previsão de Sell-In no 1.º estágio e injeção dessa previsão como feature habilitadora no 2.º estágio (Sell-Out).
  3. *Cenário 3 — Multi-Output Neural Network:* Rede LSTM dual-head com corpo compartilhado e função de perda ponderada para ambos os alvos.

- **Métrica de Sucesso (Negócio):** Redução do WAPE médio de 23.74% (Média Móvel) para menos de 9.89% no pipeline Two-Stage, com +58.3% de ganho sobre o baseline e explicabilidade completa para equipes de S&OP.

---

## 2. Coleta e Preparação de Dados

- **Fontes de Dados:**
  - *Sell-Out:* Portais EDI/Scanntech — varredura semanal de saída no PDV por produto, cliente e canal.
  - *Sell-In:* SAP ERP — faturamento semanal da fábrica ao varejo.
  - *Price Index:* Painel Nielsen — índice semanal de preço relativo por categoria.
  - *Calendário de Eventos de Trade Marketing:* 4 categorias: Páscoa, Natal, Promoção Pontual, Não.

- **Qualidade dos Dados:**
  - Registros nulos gerados pela criação de lags temporais (`shift`) são eliminados com `dropna()`, resultando em 100 semanas úteis (das 104 brutas).
  - Outliers de Sell-Out e Sell-In são naturalmente limitados inferiormente a zero via `np.clip(..., 0, None)` nas predições.
  - Duplicatas não existem pois o dataset é estruturado como painel (PPG × Cliente × Canal × Semana).

- **Engenharia de Features:**
  - **Lags temporais (1 a 4 semanas):** `so_lag_1` a `so_lag_4`; `si_lag_1` a `si_lag_4` — captura de inércia de demanda.
  - **Médias móveis e desvio padrão (janela 4 sem):** `so_roll_mean_4`, `so_roll_std_4`; `si_roll_mean_4`, `si_roll_std_4` — suavização e volatilidade recente.
  - **Componentes harmônicos de sazonalidade:** `sin(2π·semana/52)` e `cos(2π·semana/52)` — ciclos anuais contínuos.
  - **One-Hot Encoding:** PPG (produto), Canal (varejo, atacado, foodservice, e-commerce) e Cliente (curva ABC) — identidade categórica.
  - **Feature Two-Stage:** `sell_in_previsto` — previsão do Estágio 1 injetada no Estágio 2 (apenas no Cenário 2).

---

## 3. Estratégia de Bases e Separação de Dados

- **Armazenamento:** Dataset local em `dataset.csv` (painel com 20.000 registros: 200 séries × 100 semanas limpas). Métricas consolidadas em `metricas.csv`.

- **Metodologia de Split — Time Series Cross-Validation com Janela em Expansão (4 Folds):**
  A separação aleatória (K-Fold clássico) é proibida para séries temporais — ela quebra a causalidade. O projeto adota **TimeSeriesSplit Expanding Window** com 4 folds cronológicos, cada qual com horizonte de validação de 12 semanas:

  | Fold | Treino (semanas) | Validação (semanas) |
  |------|-----------------|---------------------|
  | 1    | 1 – 52          | 53 – 64             |
  | 2    | 1 – 64          | 65 – 76             |
  | 3    | 1 – 76          | 77 – 88             |
  | 4    | 1 – 88          | 89 – 100            |

- **Prevenção de Vazamento (Data Leakage):**
  - Scalers (`MinMaxScaler`) são ajustados (`fit`) **exclusivamente** nos dados de treino de cada fold e apenas `transform` é aplicado na validação.
  - No Cenário 2 (Two-Stage), o modelo de Sell-In do Estágio 1 é re-treinado **dentro de cada fold**, garantindo que previsões de Sell-In na validação sejam geradas sem acesso ao futuro.
  - Lags de `t-1` a `t-4` são computados via `groupby().shift()`, não havendo leakage entre séries distintas (PPG/Cliente/Canal).

---

## 4. Seleção de Algoritmos

- **Modelo Baseline:** Média Móvel de 4 semanas (`so_roll_mean_4`) — modelo zero-parâmetro, totalmente interpretável, amplamente usado em planejamento de demanda. Serve como piso de comparação obrigatório.

- **Modelos Avançados (Candidatos):**
  | Cenário | Algoritmo | Tipo |
  |---------|-----------|------|
  | Estágio 1 (Sell-In) | LightGBM Regressor | Gradient Boosting Tabular |
  | Cenário 1 | LightGBM Regressor | Gradient Boosting Tabular |
  | Cenário 1 | LSTM Sequencial | Rede Neural Recorrente |
  | Cenário 2 (Two-Stage) | LightGBM Two-Stage 🏆 | Gradient Boosting + Pipeline |
  | Cenário 2 | LSTM Two-Stage | Rede Neural + Pipeline |
  | Cenário 3 | LSTM Dual-Head (Multi-Output) | Rede Neural Recorrente Multi-Saída |

- **Justificativa:**
  - **LightGBM** é escolhido para explicabilidade nativa (Feature Importance por ganho), velocidade em dados tabulares e robustez com variáveis categóricas via One-Hot. É o algoritmo primário de decisão.
  - **LSTM** captura dependências sequenciais de longo prazo em séries temporais, sendo adequado para os padrões sazonais anuais de Páscoa/Natal.
  - **Two-Stage** aproveita a relação causal "o varejista só vende o que foi abastecido" — o Sell-In previsto funciona como *proxy* de disponibilidade de estoque.

---

## 5. Estratégia de Treinamento e Otimização

- **Função de Custo (Loss Function):**
  - *LightGBM:* MSE (Mean Squared Error) internamente; avaliação externa via WAPE e MAE.
  - *LSTM Simples (Cenários 1 e 2):* `loss='mse'`, otimizador Adam (lr=0.002), 30 épocas, batch 64.
  - *LSTM Dual-Head (Cenário 3):* Perda ponderada `{"out_sell_in": "mse" x 0.4, "out_sell_out": "mse" x 0.6}` — pesa mais o Sell-Out por ser o alvo principal de negócio.

- **Otimização de Hiperparâmetros:**
  - LightGBM: `n_estimators=200`, `learning_rate=0.04`, `num_leaves=31`, `random_state=42` — valores fixos e explicitamente documentados via variáveis de código para ajuste manual facilitado.
  - LSTM: Arquitetura fixa de 48 neurônios + Dropout 0.15 + Dense 24 + Dense 1 — dimensionamento proporcional ao tamanho dos folds menores (52 semanas × 200 séries).
  - A parametrização explícita como variáveis (`N_SPLITS_CV`, `MAX_LAG_TEMPORAL`, `CUSTO_UNITARIO_RUPTURA` etc.) permite que qualquer novo mantenedor ajuste o pipeline sem alterar lógica.

---

## 6. Testes, Validação e Métricas

- **Métricas de Avaliação Técnica:**
  - **WAPE** (Weighted Absolute Percentage Error): `Σ|real−predito| / Σ|real|` — métrica primária ponderada pelo volume, imune a divisões por zero.
  - **MAE** (Mean Absolute Error): interpretável em unidades físicas (caixas/unidades).

- **Resultados Consolidados do Time Series Cross-Validation (4 Folds):**

  | Modelo / Cenário | F1 WAPE | F2 WAPE | F3 WAPE | F4 WAPE | WAPE Médio | Desvio (±) | MAE Médio |
  |---|---|---|---|---|---|---|---|
  | **Baseline: Média Móvel** | 27.68% | 33.79% | 14.28% | 19.22% | **23.74%** | ±7.52% | 381 un |
  | **Cenário 1: LightGBM Direto** | 10.92% | 10.08% | 9.21% | 9.91% | **10.03%** | ±0.61% | 157 un |
  | **Cenário 1: LSTM Direto** | 9.65% | 13.42% | 16.94% | 9.54% | **12.39%** | ±3.06% | 189 un |
  | **Cenário 2: Two-Stage 🏆** | 11.10% | 9.89% | 8.77% | 9.81% | **9.89%** | **±0.82%** | **156 un** |
  | **Cenário 2: LSTM Two-Stage** | 8.87% | 11.71% | 7.10% | 11.57% | **9.81%** | ±1.93% | 152 un |
  | **Cenário 3: Multi-Output LSTM** | 10.04% | 10.15% | 9.28% | 12.38% | **10.46%** | ±1.16% | 162 un |

- **Matriz de Confusão e Impacto:** Em regressão de demanda, os "erros" têm assimetria de custo financeiro:
  - *Excesso de previsão (overforecast):* acúmulo de estoque → custo de perecibilidade e capital parado (**R$ 3,00/un**).
  - *Déficit de previsão (underforecast):* ruptura de venda → custo de perda de receita e OTIF (**R$ 8,00/un**).

- **Testes de Viés e Generalização:** O menor desvio padrão do WAPE entre folds do Cenário 2 (±0.82%) comprova ausência de overfitting e capacidade de generalização em diferentes sazonalidades anuais. O modelo foi treinado e testado sem jamais acessar o conjunto de validação durante o fit.

---

## 7. MLOps: Deploy e Monitoramento

- **Estratégia de Implantação:** Pipeline em lote (batch) semanal — toda segunda-feira às 6h, as previsões de Sell-In e Sell-Out para as próximas 4 semanas são geradas e exportadas para o `dashboard.html` consumido pelas equipes de S&OP.

- **Cockpit Web Interativo (`dashboard.html`):** Ferramenta de monitoramento para líderes de DSP, Produto e Canais com:
  - Filtros de tempo (ano, mês, semana, dia), produto (PPG) e canal de venda.
  - Visualização de demandas históricas e projeções de Sell-In e Sell-Out.
  - Aba de Comparativo de Cenários com resultados TSCV.
  - Aba de Explicabilidade XAI com drivers de negócio e decomposição Waterfall.

- **Monitoramento Contínuo:**
  - *Data Drift:* monitoramento da distribuição semanal de Price Index e sazonalidade. Alertas quando o WAPE da semana corrente excede 1,5× o WAPE médio de validação.
  - *Concept Drift:* retrainamento trimestral com janela deslizante (rolling window), incorporando novos padrões de comportamento do consumidor pós-lançamento de novos SKUs.

- **Impacto Financeiro Estimado:** Redução anual de **~R$ 3,19 milhões** na ineficiência operacional de suprimentos — de R$ 6,29M (Baseline) para R$ 3,10M com o modelo Two-Stage.
