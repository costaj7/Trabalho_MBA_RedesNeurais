# O Fim do Efeito Chicote: IA Dual-Target para Sell-In & Sell-Out em DSP

**Roteiro de Apresentação Executiva — Template 3 FGV (3 Slides)**  
**Instituição:** Fundação Getulio Vargas (FGV)  
**Curso:** MBA em Inteligência Artificial e Analytics Aplicados a Negócios  
**Disciplina:** Redes Neurais Aplicadas a Negócios  
**Professor:** Marco Fidos  
**Aluno:** João Pedro de Alencar Costa  

---

# Slide 1: O Fim do Efeito Chicote — Da Média Móvel à IA Dual-Target
**Subtítulo:** Como prever Sell-In e Sell-Out simultaneamente elimina R$ 3,19 milhões em perdas anuais na Nestlé

- **O Desafio Atual:** O planejamento tradicional de DSP para 10 marcas de chocolate em 20 grandes clientes e 4 canais opera com médias móveis e heurísticas determinísticas, gerando **WAPE de 23,74%** e custando **R$ 6,29 milhões anuais** em descarte por validade (*shelf-life*) e perda de receita por ruptura (*stockout*).

- **A Limitação Atual (Por que heurísticas foram descartadas):** Regras estáticas preveem o Sell-Out no vácuo, ignorando o abastecimento real do lojista (Sell-In) e a elasticidade cruzada de preço (Price Index). Sem saber se a gôndola estará abastecida, heurísticas determinísticas subestimam rupturas na Páscoa/Natal e superestimam vendas na calmaria.

- **A Visão com Inteligência Artificial:** Um pipeline de Redes Neurais em dois estágios: primeiro prevê o Sell-In (o que será faturado) e injeta essa previsão como sinal habilitador de estoque no segundo estágio para prever o Sell-Out (o que será consumido). Validação rigorosa por **Time Series Cross-Validation (4 Folds Expandidos)** garante **WAPE de 9,89%** e total robustez estatística para decisões de S&OP.

---

# Slide 2: Como a Nossa IA Funciona — Bastidores do Two-Stage Pipeline
**Subtítulo:** Três cenários formalmente testados, um campeão validado por Time Series Cross-Validation

- **Nossos Dados:** Histórico de 2 anos (104 semanas) de Sell-Out (Scanntech/EDI) e Sell-In (SAP ERP), Price Index (Nielsen) e calendário promocional de trade marketing (Páscoa, Natal, Promoção Pontual). Painel balanceado de 200 séries temporais × 100 semanas limpas = 20.000 observações.

- **A Abordagem Inteligente — Comparação Formal dos Cenários:**
  * *Baseline (Média Móvel 4 sem):* WAPE Médio CV = **23,74%** (R$ 6,29M em custos de ineficiência).
  * *Cenário 1 (Modelagem Direta LightGBM/LSTM):* WAPE Médio CV = **10,03% / 12,39%**.
  * *Cenário 3 (Multi-Output LSTM Dual-Head):* WAPE Médio CV = **10,46%** (perda compartilhada 40% Sell-In / 60% Sell-Out).
  * *Cenário 2 (Two-Stage Pipeline Campeão ):* WAPE Médio CV = **9,89% (±0,82%)** e MAE de **156 un** — vitória em todos os 4 folds temporais e ganho de **+58,3%** sobre o baseline.

- **Integração Fluida e Explicabilidade (XAI):** Cada previsão é decomposta e auditável para diretores de S&OP: Sazonalidade & Eventos (38,4%), Sinal de Abastecimento Sell-In (24,2%), Inércia de Vendas (18,6%), Elasticidade de Preço (11,5%) e Canal/Cliente (7,3%) — representada via Waterfall (Base + Páscoa + Preço + Abastecimento).

---

# Slide 3: O Impacto e a Jornada até a Entrega
**Subtítulo:** R$ 3,19M economizados ao ano, Payback de 1,5 meses, ROI de 515,8% e roadmap de implantação

- **Impacto e Viabilidade Econômica Comprovada:**
  - **CAPEX de Construção:** R$ 380.000,00 (Squad de IA por 4 meses + Infraestrutura Cloud + Integrações ERP).
  - **OPEX de Sustentação:** R$ 138.000,00/ano (R$ 11.500/mês em cloud batch, MLOps e observabilidade).
  - **Benefício Líquido Ano 1:** R$ 2.672.000,00 (Ano 1) e R$ 3.052.000,00/ano (Anos seguintes).
  - **ROI Financeiro Ano 1:** **515,8%** sobre investimento total (CAPEX + OPEX) e **703,2%** sobre CAPEX.
  - **Payback Simples:** **1,5 meses (~45 dias)** pós Go-Live (Breakeven na 7.ª semana).
  - **VPL em 5 Anos (12% a.a.):** **R$ 9.815.420,00**.

- **Validação Segura e MLOps:**
  - Monitoramento contínuo de Data Drift (Price Index) e Concept Drift (alerta automático se WAPE semanal > 14,8%).
  - Retreinamento trimestral automatizado com janela deslizante de 104 semanas.
  - Período de **Shadow Mode de 4 semanas** rodando a IA em paralelo ao planejamento manual antes da virada oficial.

- **Próximos Passos (Roadmap de Implantação):**
  1. *Semanas 1–4:* Integração de APIs de dados (SAP ERP + Scanntech) e pipeline automatizado CI/CD.
  2. *Semanas 5–8:* Período de Shadow Mode com validação lado a lado pelos líderes de DSP.
  3. *Mês 3:* Go-Live oficial com disponibilização do Cockpit Web (`dashboard.html`) para S&OP.
  4. *Trimestral:* Retreinamento contínuo e expansão para outras categorias de confeitaria.
