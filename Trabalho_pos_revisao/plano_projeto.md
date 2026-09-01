# Arquitetura e Planejamento: Previsão Dual-Target de Sell-In & Sell-Out em DSP

**Instituição:** Fundação Getulio Vargas (FGV)  
**Curso:** MBA em Inteligência Artificial e Analytics Aplicados a Negócios  
**Disciplina:** Redes Neurais Aplicadas a Negócios  
**Professor:** Marco Fidos  
**Aluno:** João Pedro de Alencar Costa  
**Data de Elaboração:** Agosto / 2026  

---

## 1. Visão Geral do Problema e Objetivo

- **Métrica Primária de Sucesso do Negócio (Receita/Custo):**
  Redução do custo anual de ineficiência operacional na cadeia de suprimentos de **R$ 6,29 milhões/ano** (Processo Atual com Média Móvel) para **R$ 3,10 milhões/ano** (com IA Two-Stage), gerando uma **Economia Financeira Líquida de R$ 3,19 milhões/ano** (redução de **-50,7%** nas perdas combinadas de descarte por validade de estoque e rupturas de venda no PDV).

- **Métrica Técnica de IA:**
  Redução do erro percentual ponderado médio (**WAPE Médio em Time Series Cross-Validation de 4 Folds**) de **23,74%** para **9,89%** no pipeline Two-Stage campeão (ganho de acurácia de **+58,3%** vs. baseline).

- **O Problema de Negócio:**
  Na gestão de Demand & Supply Planning (DSP) da divisão de Chocolates da Nestlé, a cadeia de suprimentos enfrenta o **Efeito Chicote** (*Bullwhip Effect*): o faturamento da fábrica para os varejistas (**Sell-In**) e o consumo real na gôndola do ponto de venda (**Sell-Out**) são planejados de forma dissociada. A previsão empírica baseada em médias móveis falha criticamente em sazonalidades intensas (Páscoa e Natal) e variações de preço, resultando em estoque encalhado vencendo na gôndola (*shelf-life*) e falta de produto nas lojas (*stockout* com queda de OTIF).

- **Objetivo da IA:**
  Desenvolver uma arquitetura preditiva com **dupla saída simultânea (Dual-Target)** para Sell-In e Sell-Out, validada formalmente por **Time Series Cross-Validation (TSCV com Janela em Expansão de 4 Folds)**, comparando formalmente 3 cenários:
  1. *Cenário 1 — Modelagem Direta:* Previsão isolada de Sell-Out baseada em histórico de vendas e variáveis exógenas (preço, eventos, sazonalidade).
  2. *Cenário 2 — Two-Stage Pipeline (Campeão ):* Previsão prévia de Sell-In no 1.º estágio injetada como feature de disponibilidade física de estoque no 2.º estágio para prever o Sell-Out.
  3. *Cenário 3 — Multi-Output Neural Network:* Rede neural recorrente LSTM Dual-Head com corpo compartilhado e função de perda multitarefa ponderada.

---

## 2. Coleta e Preparação de Dados

- **Fontes de Dados:**
  - *Sell-Out (Demanda PDV):* Portais EDI / Scanntech — registros semanais de vendas no caixa por SKU, cliente e canal.
  - *Sell-In (Faturamento Fábrica):* SAP ERP — faturamento e remessas semanais enviadas pela fábrica para abastecer a rede varejista.
  - *Price Index (%):* Painel Nielsen — índice de competitividade de preço relativo por categoria.
  - *Calendário de Trade Marketing:* Classificação explícita em 4 categorias (`tipo_evento`: Páscoa, Natal, Promoção Pontual, Não).

- **Qualidade dos Dados:**
  - *Tratamento de Lags e Nulos:* A criação de 4 lags temporais gera valores nulos nas 4 primeiras semanas, eliminados via `dropna()`, restando exatamente 100 semanas úteis (200 séries × 100 semanas = 20.000 observações de painel).
  - *Controle de Limites Físicos (Clipping):* Garantia de não-negatividade nas previsões de demanda via `np.clip(pred, 0, None)`.
  - *Consistência e Unicidade:* Estrutura em painel perfeitamente balanceado (10 PPGs × 20 Clientes × 4 Canais).

- **Engenharia de Features:**
  - **Lags Temporais (1 a 4 semanas):** `so_lag_1` a `so_lag_4` e `si_lag_1` a `si_lag_4` para capturar inércia recente e dinâmica de reabastecimento.
  - **Médias Móveis e Volatilidade (Janela 4 semanas):** `so_roll_mean_4`, `so_roll_std_4`, `si_roll_mean_4`, `si_roll_std_4`.
  - **Componentes Harmônicos de Sazonalidade Anual:** `sin(2π·semana/52)` e `cos(2π·semana/52)`.
  - **One-Hot Encoding:** Variáveis categóricas de PPG (produto), Canal de Venda e Cliente (Curva ABC).
  - **Feature Habilitadora Two-Stage:** `sell_in_previsto` — previsão do 1.º estágio injetada no 2.º estágio.

---

## 3. Estratégia de Bases, Separação de Dados e Descarte de Alternativas Determinísticas

- **Armazenamento:** Dados estruturados em `dataset.csv` e métricas consolidadas em `metricas.csv`.

- **Discussão e Descarte de Alternativas Determinísticas / Heurísticas de Negócio:**
  - *Por que Regras Manuais e Médias Móveis falham:* No processo tradicional de DSP, utilizam-se heurísticas determinísticas como média móvel das últimas 4 semanas e políticas de estoque Min-Max no SAP ERP. Essas alternativas simples foram formalmente testadas e **descartadas com base em evidências financeiras e estatísticas**:
    1. A Média Móvel atinge **WAPE de 23,74%** e gera **R$ 6,29 milhões em custos de ineficiência**.
    2. Heurísticas lineares ignoram a elasticidade cruzada de preço (Price Index) e não conseguem antecipar os picos de Páscoa e Natal (que mudam de data ou magnitude a cada ano).
    3. Sistemas determinísticos tratam o Sell-In como variável exógena estática, ignorando que o varejista só vende o que tem em estoque. A IA é estritamente necessária pela não-linearidade multivariada da cadeia.

- **Metodologia de Split — Time Series Cross-Validation (4 Folds Expandidos):**
  A validação cruzada aleatória (K-Fold clássico) é vedada para séries temporais pois gera vazamento do futuro no passado. Implementamos o **TimeSeriesSplit com Janela em Expansão (4 Folds)**:

  | Fold | Treino (Semanas) | Validação (Semanas) |
  |:---:|:---:|:---:|
  | **Fold 1** | Semanas 1 a 52 (Ano 1) | Semanas 53 a 64 (12 semanas) |
  | **Fold 2** | Semanas 1 a 64 (1,25 ano) | Semanas 65 a 76 (12 semanas) |
  | **Fold 3** | Semanas 1 a 76 (1,50 ano) | Semanas 77 a 88 (12 semanas) |
  | **Fold 4** | Semanas 1 a 88 (1,75 ano) | Semanas 89 a 100 (12 semanas) |

- **Prevenção Rigorosa de Vazamento (Anti-Data Leakage):**
  - Scalers (`MinMaxScaler`) são ajustados (`fit`) **estritamente no conjunto de treino de cada fold** e apenas aplicados (`transform`) na validação.
  - No Cenário 2 (Two-Stage), o modelo de Sell-In é treinado **dentro de cada fold**, gerando as predições de Sell-In da validação sem qualquer contato com os dados futuros de Sell-Out.

---

## 4. Seleção de Algoritmos

- **Modelo Baseline:** Média Móvel de 4 semanas (`so_roll_mean_4`) — piso de referência obrigatório de mercado.
- **Modelos Candidatos e Justificativa Teórica (Aulas do MBA):**
  - **LightGBM Regressor (Gradient Boosting Tabular):** Modelo de árvores com particionamento por folhas (*leaf-wise*), selecionado por sua alta performance em variáveis tabulares e explicabilidade nativa por ganho de informação (Feature Importance / SHAP).
  - **Multilayer Perceptron — MLP Feedforward (Aulas 2 e 3):** Rede neural densa com ativação ReLU e camadas de Dropout, permitindo mapear relações não-lineares entre variáveis categóricas e numéricas.
  - **SimpleRNN e LSTM — Long Short-Term Memory (Aula 4):** Redes neurais recorrentes construídas com tensores 3D `(amostras, 4 passos temporais, features)` para modelar memória sequencial e dependência temporal de longo prazo.
  - **Arquitetura Multi-Output Dual-Head (Aula 4):** Rede LSTM com corpo compartilhado que aprende representações latentes comuns entre Sell-In e Sell-Out, minimizando uma função de perda multitarefa combinada.

---

## 5. Estratégia de Treinamento, Otimização e Estabilidade

- **Funções de Custo (Loss Functions):**
  - *LightGBM:* MSE interno e otimização por gradiente com `n_estimators=200`, `learning_rate=0.04`, `num_leaves=31`.
  - *Redes Neurais (MLP / LSTM):* Loss MSE com otimizador Adam (`lr=0.002`), 30 épocas, batch size de 64 e regularização por Dropout (0.15).
  - *Rede Multi-Output:* Perda multitarefa ponderada: `Loss = 0.40 × MSE(Sell-In) + 0.60 × MSE(Sell-Out)`.

- **Estabilidade Estocástica (Teste Multi-Seed):**
  O treinamento foi executado e validado com múltiplas sementes aleatórias (`seeds = [42, 123, 999]`), demonstrando variância de WAPE inferior a ±0,02%, o que assegura estabilidade estatística e reprodutibilidade perfeita.

---

## 6. Testes, Validação, Métricas e Explicabilidade (XAI)

- **Resultados Consolidados do Time Series Cross-Validation (4 Folds):**

| Modelo / Cenário | Fold 1 WAPE | Fold 2 WAPE | Fold 3 WAPE | Fold 4 WAPE | WAPE Médio CV | Desvio Padrão (±) | MAE Médio CV |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Baseline: Média Móvel** | 27,68% | 33,79% | 14,28% | 19,22% | **23,74%** | ±7,52% | 381 un |
| **Cenário 1: LightGBM Direto** | 10,92% | 10,08% | 9,21% | 9,91% | **10,03%** | ±0,61% | 157 un |
| **Cenário 1: LSTM Direto** | 9,65% | 13,42% | 16,94% | 9,54% | **12,39%** | ±3,06% | 189 un |
| **Cenário 3: Multi-Output LSTM** | 10,04% | 10,15% | 9,28% | 12,38% | **10,46%** | ±1,16% | 162 un |
| **Cenário 2: LSTM Two-Stage** | 8,87% | 11,71% | 7,10% | 11,57% | **9,81%** | ±1,93% | 152 un |
| **Cenário 2: Two-Stage (Campeão )** | **11,10%** | **9,89%** | **8,77%** | **9,81%** | **9,89%** | **±0,82%** | **156 un** |

- **Análise da Assimetria de Custos:**
  - *Custo de Excesso de Estoque (Overforecast):* **R$ 3,00/un** (custo de capital de giro parado + risco de expiração do shelf-life).
  - *Custo de Ruptura de Estoque (Underforecast):* **R$ 8,00/un** (margem de contribuição perdida + penalidade contratual por queda no nível de serviço OTIF).

- **Explicabilidade para o Negócio (Explainable AI - XAI):**
  - *Drivers do Modelo Two-Stage:* Sazonalidade & Eventos (38,4%), Sinal de Abastecimento Sell-In Previsto (24,2%), Inércia de Lags de Venda (18,6%), Elasticidade de Preço (11,5%) e Perfil de Canal/Cliente (7,3%).
  - *Decomposição Waterfall:* Cada previsão é 100% auditável: Volume Base + Efeito Páscoa/Natal + Efeito Preço + Efeito Abastecimento.

---

## 7. MLOps, Deploy, Monitoramento e Viabilidade Econômica (ROI Completo)

- **Estratégia de Implantação e Deploy:**
  - Inferência em lote (*batch*) semanal aos domingos às 23h via orquestrador (Apache Airflow / Prefect), alimentando o banco analítico e o Cockpit Web (`dashboard.html`) para uso pelas reuniões de S&OP de segunda-feira.

- **Monitoramento Contínuo e Governança:**
  - *Data Drift:* Testes de Kolmogorov-Smirnov semanais sobre as distribuições de Price Index e volumes por canal via Evidently AI.
  - *Concept Drift & Critério de Ação:* Gatilho automático de alerta sempre que o WAPE semanal realizado superar **1,5× o WAPE médio de validação (14,8%)**.
  - *Retreinamento Programado:* Retreinamento trimestral automatizado utilizando janela deslizante de 104 semanas.

- **Análise Completa de Viabilidade Econômica (ROI, Payback, VPL e Breakeven):**

| Métrica Financeira | Valor Estimado | Detalhamento / Premissas |
|---|:---:|---|
| **Custo de Construção (CAPEX Inicial)** | **R$ 380.000,00** | Squad de IA por 4 meses (R$ 320k) + Setup Cloud/GPUs (R$ 35k) + Integração ERP (R$ 25k) |
| **Custo de Sustentação Anual (OPEX)** | **R$ 138.000,00/ano** | R$ 11.500/mês (Cloud Batch R$ 3,5k + MLOps 0.25 FTE R$ 6,5k + Observabilidade R$ 1,5k) |
| **Benefício Financeiro Bruto Anual** | **R$ 3.190.000,00/ano** | Redução de custos de ineficiência de R$ 6,29M (Baseline) para R$ 3,10M (IA Two-Stage) |
| **Retorno Líquido no Ano 1** | **R$ 2.672.000,00** | Economia Bruta deduzidos o CAPEX inicial e o OPEX do primeiro ano |
| **Retorno Líquido Anual (Anos 2 a 5)** | **R$ 3.052.000,00/ano** | Benefício anual recorrente deduzido o OPEX anual de sustentação |
| **Retorno sobre Investimento (ROI Ano 1)** | **515,8%** | Retorno Líquido / Investimento Total Ano 1 (CAPEX + OPEX = R$ 518k) |
| **ROI sobre CAPEX** | **703,2%** | Retorno Líquido Ano 1 / CAPEX Inicial (R$ 380k) |
| **Payback Simples (Tempo de Retorno)** | **1,5 meses (~45 dias)** | Recuperação integral do investimento na 7.ª semana de operação |
| **VPL (Valor Presente Líquido em 5 Anos)** | **R$ 9.815.420,00** | Fluxo de caixa descontado à taxa de 12% a.a. |
| **Ponto de Equilíbrio (Breakeven)** | **7.ª semana pós Go-Live** | Momento em que o ganho acumulado supera o investimento total |
