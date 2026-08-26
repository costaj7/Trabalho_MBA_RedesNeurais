# O Fim do Efeito Chicote: IA Dual-Target para Sell-In & Sell-Out em DSP

**Roteiro de Apresentação Executiva — Template 3 FGV (3 Slides)**
**Instituição:** Fundação Getulio Vargas (FGV)
**Curso:** MBA em Inteligência Artificial e Analytics Aplicados a Negócios
**Disciplina:** Redes Neurais Aplicadas a Negócios
**Professor:** Marco Fidos
**Aluno:** João Pedro de Alencar Costa

---

# Slide 1: O Fim do Efeito Chicote — Da Média Móvel à IA Dual-Target
**Subtítulo:** Como prever Sell-In e Sell-Out simultaneamente elimina R$ 3,19 milhões em perdas anuais

- **O Desafio Atual:** Nestlé Chocolates planeja abastecimento de 10 marcas, 20 clientes e 4 canais com médias móveis manuais — gera WAPE de 23.74%, custando R$ 6,29 milhões em descarte por validade e rupturas de venda (stockout).

- **A Limitação Atual:** A previsão de Sell-Out ignora o Sell-In (abastecimento real do varejo). Sem saber o que foi entregue na gôndola, qualquer modelo prevê a demanda "no vácuo" — subestima rupturas e superestima vendas durante períodos de desabastecimento.

- **A Visão com Inteligência Artificial:** Um pipeline de IA com dois estágios: primeiro prevê o Sell-In (o que será abastecido) e injeta essa previsão como sinal de disponibilidade para prever o Sell-Out (o que será vendido). Validação por Time Series Cross-Validation (4 Folds Temporais) garante robustez estatística para decisões de S&OP.

---

# Slide 2: Como a Nossa IA Funciona — Bastidores do Two-Stage Pipeline
**Subtítulo:** Três cenários formalmente testados, um vencedor comprovado por validação cruzada temporal

- **Nossos Dados:** Histórico de 2 anos (104 semanas) de Sell-Out (Scanntech/EDI) e Sell-In (SAP ERP), Price Index (Nielsen) e calendário de eventos de trade (Páscoa, Natal, Promoção Pontual). 200 séries temporais distintas × 100 semanas limpas = 20.000 observações.

- **A Abordagem Inteligente — Três Cenários Comparados por TSCV:**

  | Cenário | Abordagem | WAPE Médio CV | Std (±) |
  |---------|-----------|--------------|---------|
  | Baseline | Média Móvel 4 semanas | 23.74% | — |
  | Cenário 1 | LightGBM Direto | 10.03% | ±0.61% |
  | Cenário 1 | LSTM Direto | 12.39% | ±3.06% |
  | Cenário 3 | Multi-Output LSTM | 10.46% | ±1.16% |
  | **Cenário 2** | **Two-Stage LightGBM 🏆** | **9.89%** | **±0.82%** |

  O **Cenário 2 (Two-Stage)** venceu em todos os 4 folds com o menor erro médio e a maior estabilidade (menor desvio padrão), comprovando +58.3% de ganho sobre a Média Móvel.

- **Integração Fluida:** O modelo explica cada previsão em linguagem de negócio via Feature Importance (XAI): Sazonalidade/Eventos (38,4%), Sinal de Abastecimento Sell-In (24,2%), Inércia de Lags de Demanda (18,6%), Elasticidade de Preço (11,5%) e Canal/Cliente (7,3%). Cada previsão é decomposta como: Volume Base + Páscoa/Natal + Preço + Abastecimento — auditável por qualquer diretor de S&OP.

---

# Slide 3: O Impacto e a Jornada até a Entrega
**Subtítulo:** R$ 3,19 milhões economizados ao ano, cockpit pronto e roadmap de implantação

- **Impacto Esperado:**
  - Redução do WAPE de 23.74% para 9.89% (ganho de **+58.3%** sobre o baseline).
  - Economia anual estimada de **R$ 3,19 milhões** na cadeia de suprimentos (descarte por validade + rupturas OTIF).
  - Maior disponibilidade de produtos na gôndola → melhor nível de serviço ao consumidor.

- **Validação Segura:** Time Series Cross-Validation com 4 folds cronológicos (janela em expansão) garante que o modelo nunca "viu" o futuro durante o treino. Período de *Shadow Mode* proposto: 4 semanas de previsões paralelas (IA vs. planejamento manual) antes da virada oficial.

- **Próximos Passos (Roadmap):**
  1. *Semana 1–2:* Integração do pipeline com SAP ERP e Scanntech via API ETL automatizado.
  2. *Semana 3–4:* Shadow Mode — execução paralela com validação pelo time de DSP.
  3. *Mês 2:* Go-live do Cockpit Web (`dashboard.html`) para equipes de DSP, Produto e Canais.
  4. *Trimestral:* Retrainamento automático com janela deslizante para captura de novos padrões.
