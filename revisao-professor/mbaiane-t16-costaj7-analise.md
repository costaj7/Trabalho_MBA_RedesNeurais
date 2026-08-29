# Análise — João Pedro de Alencar Costa (`costaj7`)

**Projeto:** Previsão Dual-Target de Sell-In & Sell-Out em DSP (Demand & Supply Planning) — Nestlé Chocolates
**Repositório:** [costaj7/Trabalho_MBA_RedesNeurais](https://github.com/costaj7/Trabalho_MBA_RedesNeurais)
**Arquivos analisados:** `notebook.ipynb`, `codigo.py`, `plano_projeto.md`, `roteiro_apresentacao.md`, `metricas.csv`, `impacto_financeiro.csv`, `mbaiane-t16-costaj7-Previsao-SellIn-SellOut-DSP.pptx`

---

## 1. Abertura

João Pedro, parabéns por concluir o projeto! Como Especialista de Tecnologia na Nestlé com 7 anos de casa, você escolheu atacar um problema que só quem vive o dia a dia de DSP enxerga com essa clareza — o efeito chicote entre o que a fábrica abastece (Sell-In) e o que o consumidor de fato leva na gôndola (Sell-Out). A ideia de usar a previsão de Sell-In como sinal de disponibilidade dentro do próprio pipeline de Sell-Out (Two-Stage) é uma modelagem elegante e mostra domínio real do processo de negócio, não só do ferramental estatístico.

## 2. Resumo do projeto

O projeto usa um painel sintético de 200 séries temporais (10 marcas × 20 clientes × 4 canais, ~2 anos/104 semanas) para prever Sell-In e Sell-Out semanais de chocolates. Compara um baseline de Média Móvel contra três abordagens formais: Cenário 1 (LightGBM/MLP/LSTM prevendo Sell-Out isoladamente), Cenário 2 (pipeline Two-Stage, injetando o Sell-In previsto como feature do Sell-Out — o "campeão") e Cenário 3 (LSTM Multi-Output com duas cabeças de saída). A métrica de avaliação é o WAPE, e o resultado é traduzido em impacto financeiro (custo de excesso vs. ruptura de estoque).

## 3. Nota por critério

### Critérios de negócio (peso maior)

**1. Aderência ao negócio — 9,2/10**
1.1. Métrica de sucesso nomeada como receita/custo: **4** — a métrica primária declarada é o WAPE ("Redução do WAPE médio de 23.74% para menos de 9.89%", `plano_projeto.md` seção 1), mas está sempre emoldurada por custo explícito ("R$ 6,29 milhões em perdas anuais", mesmo parágrafo; título do Slide 1 do roteiro: "eliminar R$ 3,19 milhões em perdas anuais").
1.2. Métrica quantificada: **5** — WAPE 23,74%→9,89%, R$6,29M, R$3,19M, todos numéricos e explícitos em `plano_projeto.md` e no pptx.
1.3. Conexão explícita entre métrica técnica e impacto de negócio: **5** — a célula rotulada `Célula 10: Impacto Financeiro` no `notebook.ipynb` (rótulo interno do aluno; índice bruto 13 — a análise usa índice 0-based nas demais citações do notebook, ex.: célula 6=MinMaxScaler, célula 8=baseline, célula 9=45% de ganho) calcula de fato, a partir dos erros de previsão do Cenário 2, o custo de excesso (R$ 3,00/un) e de ruptura (R$ 8,00/un), chegando a R$ 3.325.494,25 no período de teste — não é um número solto, é derivado do erro real do modelo.

**2. Viabilidade econômica (ROI) — 2,5/10**
2.1. Custo de construção estimado: **1** — ausente em `plano_projeto.md` (dados, treinamento, mão de obra não são precificados em nenhum bloco).
2.2. Custo de sustentação estimado: **1** — a seção 7 (MLOps) descreve retraining trimestral e monitoramento de drift, mas não atribui custo a nenhum dos dois.
2.3. Retorno esperado com número: **5** — R$ 3,19 milhões/ano, explícito em `plano_projeto.md` (seção 7) e no Slide 3 do roteiro.
2.4. Comparação custo vs. retorno: **1** — nenhum payback, ROI% ou breakeven é calculado; o retorno é apresentado isoladamente, sem contrapartida de custo.

### Critérios técnicos (peso menor)

**3. Necessidade real de IA — 7,5/10**
3.1. Discute alternativa de automação/regra determinística e por que foi descartada: **4** — a Média Móvel de 4 semanas é explicitamente tratada como "o processo atual" ("Nestlé Chocolates planeja abastecimento de 10 marcas, 20 clientes e 4 canais com médias móveis manuais", `roteiro_apresentacao.md`, Slide 1 — não `plano_projeto.md`; a seção 1 desse arquivo fala em "Efeito Chicote... previstos de forma independente e com baixa acurácia", sem essa frase) e descartada com número na mão (WAPE 23,74%, R$6,29M de perda). Não há uma seção dedicada só a essa discussão, mas o raciocínio está presente e quantificado.

**4. ML tradicional vs. Redes Neurais — 10/10**
4.1. Compara explicitamente contra ML tradicional: **5** — LightGBM (Gradient Boosting) é comparado lado a lado com MLP/LSTM em todos os três cenários (`notebook.ipynb`, células 7-10), com justificativa no `plano_projeto.md` (seção 4).
4.2. Baseline simples de fato executado e comparado no notebook: **5** — Média Móvel calculada e impressa em toda célula de avaliação (ex.: célula 8, "1. Média Móvel (Baseline): MAE = 224.36 un | WAPE = 16.59%").

**5. Aderência ao conteúdo do curso — 10/10**
5.1. Nomeia arquitetura vista em aula: **5** — MLP (Aula 2/3) e LSTM simples/Two-Stage/Multi-Output Dual-Head (Aula 4) explicitamente construídos e nomeados nas células 8, 9 e 10 do `notebook.ipynb`.
5.2. Arquitetura adequada ao tipo de dado: **5** — dado é série temporal com sazonalidade (Páscoa/Natal) e lags; LSTM é escolha tecnicamente correta, com tensores 3D montados via `build_seq_tensor` (célula 6).
5.3. *(não aplicável — problema não é de texto)*

**6. Aderência ao template de projeto — 10/10**
6.1. Cobre os 7 blocos do `templates_projetos_ia.md`: **5** — `plano_projeto.md` segue exatamente as 7 seções numeradas do template, do problema de negócio ao MLOps.
6.2. Profundidade do bloco 7 (MLOps): **5** — a seção 7 de `plano_projeto.md` especifica o quê monitorar ("monitoramento da distribuição semanal de Price Index e sazonalidade" para Data Drift), com que frequência retreinar ("retrainamento trimestral com janela deslizante (rolling window)" — grafia original do arquivo — para Concept Drift) e um critério numérico explícito de quando agir ("Alertas quando o WAPE da semana corrente excede 1,5× o WAPE médio de validação") — os três elementos exigidos pela rubrica estão presentes e são concretos o bastante para orientar uma decisão real de operação, mesmo sem custo atribuído a essas rotinas (penalizado em 2.2).

**7. Correção técnica — 8,1/10**
7.1. Código executa do início ao fim sem erro: **2** — a célula `df.columns` (`notebook.ipynb`, logo após "Célula 1: Setup", `execution_count=15`) está posicionada **antes** da célula que cria a variável `df` ("Célula 2: Carregamento dos Dados", `execution_count=4`). O output dessa célula já mostra colunas de lag/rolling que só existem depois do processamento — prova de que ela foi rodada fora de ordem. Em um "Restart & Run All" a partir do topo, o notebook quebraria em `NameError: name 'df' is not defined` nessa célula.
7.2. Split antes de pré-processamento que aprende parâmetros: **5** — `MinMaxScaler().fit(X_train_base)` (célula 6) é ajustado só no treino; lags/rolling usam `groupby().shift()`, sem olhar o futuro.
7.3. Métrica adequada à distribuição/problema: **5** — WAPE (erro ponderado por volume) é apropriado para demanda com muitas séries de escalas diferentes, evitando distorções de MAPE.
7.4. Baseline avaliado no mesmo split/dados que o modelo principal: **5** — todos os modelos (baseline, LightGBM, MLP, LSTM) usam `X_test_base`/`test_enc` idênticos.

**8. Qualidade do código — 8,3/10**
8.1. Seeds fixadas: **5** — `RANDOM_SEED = 42`, `np.random.seed`, `tf.random.set_seed` e `random_state=RANDOM_SEED` em todo `LGBMRegressor` (célula 3 e demais).
8.2. Dependências declaradas: **5** — `!pip install pandas numpy ... lightgbm` e `!pip install tensorflow` explícitos (células 1 e 2).
8.3. Organização em funções/seções, sem duplicação excessiva: **3** — há boa segmentação em "Células" nomeadas e algumas funções reutilizáveis (`build_seq_tensor`, `categorizar_driver`), mas os blocos de MLP/LSTM são reescritos quase idênticos em cada cenário (células 8, 9, 10) em vez de fatorados numa função de treino única.

**9. Honestidade dos resultados — 0/10**
9.1. Resultado reportado com mais de 1 execução/seed, ou justifica por que não precisa: **1** — o `notebook.ipynb` e o `codigo.py` fazem **um único split temporal** (75/25, célula 6) e reportam um único WAPE por modelo. Nenhum dos dois arquivos contém `TimeSeriesSplit`, `KFold`, `cross_val` ou qualquer laço de fold — confirmado por busca no texto integral de `notebook.ipynb`, `codigo.py`, `app.py` e `dashboard.html`. Ainda assim, `plano_projeto.md` (seção 3), `roteiro_apresentacao.md` (Slide 1-2) e o pptx apresentam uma tabela de "Time Series Cross-Validation (4 Folds)" com WAPE médio 9,89% ±0,82% como argumento central de robustez — números que também aparecem em `metricas.csv`, mas sem nenhum código no repositório capaz de gerá-los. O resultado real e reproduzível do notebook é WAPE 9,12% (Two-Stage LightGBM) vs. 16,59% (baseline Sell-Out), um ganho de 45,0% (impresso na célula 9: "Redução de erro vs. Média Móvel: 45.0% de ganho relativo!") — não os 58,3% (23,74%→9,89%) repetidos nos materiais de negócio.
9.2. Seção de limitações presente: **1** — não há seção de limitações em `notebook.ipynb`, `plano_projeto.md` ou `roteiro_apresentacao.md` (busca por "limita" só retorna menções à limitação do *problema de negócio*, não do projeto/modelo).

## 4. Pontos fortes

- **1.3 Conexão entre métrica técnica e impacto de negócio** (5/5): a célula 10 do `notebook.ipynb` calcula custo de excesso vs. ruptura a partir dos erros de previsão de fato, não de uma estimativa solta — é o ponto mais forte do trabalho.
- **4.1 Compara explicitamente contra ML tradicional** (5/5): comparação ampla e honesta entre baseline, LightGBM e quatro variantes de rede neural no mesmo split — e o resultado, mesmo "desconfortável" para um trabalho de Redes Neurais (o campeão é um modelo de Gradient Boosting, não uma rede neural), foi mantido e reportado sem maquiagem.
- **7.2 Split antes de pré-processamento** (5/5): pipeline anti-vazamento tecnicamente correto — lags/rolling via `groupby().shift()`, scalers ajustados só no treino, e a feature Two-Stage (`sell_in_previsto`) construída com predições do próprio modelo, não com o valor real.
- **6.1 Cobertura dos 7 blocos do template** (5/5): cobertura completa e bem articulada dos 7 blocos do template, com um storytelling de negócio (efeito chicote) muito claro e um cockpit web (`dashboard.html`) de apoio à decisão.

## 5. Pontos de melhoria

- **9.1 Múltiplas execuções/seeds** (1/5): a "Time Series Cross-Validation de 4 folds" — apresentada como o argumento central de robustez em `plano_projeto.md` (seção 3), `roteiro_apresentacao.md` (Slide 2) e no pptx — não existe em nenhum código do repositório. Nem `notebook.ipynb` nem `codigo.py` implementam `TimeSeriesSplit` ou qualquer laço de fold; o resultado real do split único é WAPE 9,12% (ganho de 45,0%), não os 9,89% ±0,82% (ganho de 58,3%) citados nos materiais de negócio.
- **9.1 (cont.) `impacto_financeiro.csv` tem um segundo caso do mesmo padrão** (1/5): o arquivo — listado em "Arquivos analisados" mas não verificado no corpo da análise original — contém linhas que não correspondem a nenhum código real. A linha "SimpleRNN" (MAE 235,91/WAPE 17,44%) não retorna nenhum resultado ao buscar "SimpleRNN" em `notebook.ipynb`/`codigo.py`; a linha "MLP Two-Stage" (MAE 121,33/WAPE 8,97%) também não existe — o Cenário 2 só treina LightGBM Two-Stage e LSTM Two-Stage (`plano_projeto.md`, seção 4). Das linhas restantes, quase todas divergem dos valores reais impressos pelo notebook (ex.: MLP Direto no CSV é MAE 146,70/WAPE 10,85%, contra MAE 136,65/WAPE 10,10% na célula 8 do notebook). Só a linha do campeão (LightGBM Two-Stage, MAE 123,29/WAPE 9,12%) bate exatamente — é outro artefato do repositório com números que o código não sustenta, reforçando o achado do TSCV fabricado.
- **Feature importance do `roteiro_apresentacao.md` (Slide 2) não bate com a célula XAI real** (relacionado a 9.1/9.2): o roteiro lista "Sazonalidade/Eventos 38,4%, Sinal de Abastecimento Sell-In 24,2%, Inércia de Lags 18,6%, Elasticidade de Preço 11,5%, Canal/Cliente 7,3%", mas a célula XAI real do notebook (célula 9/índice 12) mostra "Outros 31,2%, Inércia de Lags 30,3%, Sazonalidade 11,8%, Preço 10,1%, Sinal de Abastecimento 8,7%, Perfil Produto 5,3%, Porte Lojista 2,0%, Canal 0,7%" — ordem dos drivers invertida e percentuais sem correspondência no código. O próprio Slide 4 do pptx do aluno mostra corretamente os valores reais do notebook, o que torna a inconsistência interna aos materiais do próprio aluno (roteiro vs. pptx vs. código).
- **2.1/2.2 Custo de construção e sustentação** (1/5): nenhuma estimativa de custo de dados, treino, infraestrutura ou manutenção do modelo, apesar da seção 7 (MLOps) já descrever retraining trimestral e monitoramento de drift em detalhe.
- **2.4 Comparação custo vs. retorno** (1/5): nenhum payback, ROI% ou breakeven é calculado; o retorno de R$3,19M/ano é apresentado isoladamente, sem contrapartida de custo — é o item de maior peso na rubrica que mais penaliza a nota final.
- **7.1 Código executa sem erro** (2/5): o notebook não roda do início ao fim em sequência limpa — a célula `df.columns` (execution_count=15) está posicionada antes da célula que cria `df`, indicando execução fora de ordem.

## 6. Nota final

**6,6 / 10** — O projeto tem o melhor elo negócio-técnica desta leva (erro de previsão convertido em R$ real, célula a célula), mas a nota é puxada para baixo pelos dois critérios de peso maior: viabilidade econômica sem custo de construção/sustentação, e principalmente por uma alegação central de rigor metodológico (validação cruzada de 4 folds) que não tem nenhum código correspondente no repositório — o número real e reproduzível do notebook é mais modesto (WAPE 9,12%, ganho de 45%) do que o número usado em toda a narrativa de negócio (9,89%, ganho de 58,3%).

**Nível de maturidade: PoC/protótipo.** A estratégia de MLOps (6.2) é a mais concreta desta leva — deploy semanal definido, retreino trimestral e um limiar numérico de alerta de drift (1,5× o WAPE de validação) —, mas dois bloqueios impedem avançar para piloto controlado: não há nenhuma estimativa de custo de construção ou sustentação (2.1/2.2) para contrapor aos R$3,19M de retorno, e a validação que sustenta esse retorno (TSCV de 4 folds) não existe no código — sem corrigir isso, não há base confiável para decidir colocar o modelo em produção.

## 7. Task list para evoluir o trabalho

**1. Aderência ao negócio**
- [ ] **1.1 Métrica de sucesso nomeada como receita/custo (4/5):** o Bloco B é direto — "Qual métrica de negócio define sucesso? Não acurácia técnica — receita, custo evitado, tempo economizado, risco reduzido." O WAPE ainda é uma métrica técnica; embora o plano já traduza isso em R$ 6,29 milhões de perda (seção 1), vale nomear explicitamente a métrica-alvo de negócio como "custo evitado de estoque"/"receita protegida" logo ao lado do WAPE, em vez de apresentá-los como itens paralelos. — ver `plano_projeto.md` (seção 1)

**2. Viabilidade econômica (ROI)**
- [ ] **2.1 Custo de construção (1/5):** o Bloco C trata isso como "custo computacional — treino e inferência têm custo, meça contra o orçamento disponível" e "tempo de treinamento — modelos complexos podem levar horas ou dias para treinar de novo." Nenhum dos três modelos (LightGBM, MLP, LSTM Two-Stage) tem custo de dados/treino/infraestrutura estimado — o Bloco D sugere usar placeholders visíveis ("[Inserir % de economia]...") quando não há o dado exato, aplicável aqui a custo de coleta EDI/SAP/Nielsen, tempo de treino do LightGBM/LSTM e infraestrutura do `dashboard.html`. — ver `plano_projeto.md` (seção 7, MLOps)
- [ ] **2.2 Custo de sustentação (1/5):** a seção 7 já descreve o retraining trimestral e o monitoramento semanal de drift, mas não atribui custo a nenhum dos dois — o Bloco B contrasta exatamente isso: "atualiza-se a regra manualmente (automação)" vs. "retreina-se o modelo periodicamente (IA)" é o custo recorrente que falta quantificar (horas de reprocessamento trimestral, hospedagem do `dashboard.html`, custo de monitorar o alerta de 1,5× WAPE). — ver `plano_projeto.md` (seção 7, MLOps)
- [ ] **2.4 Comparação custo vs. retorno (1/5):** o Bloco C fecha o raciocínio de seleção de algoritmo com "um modelo mais complexo só se justifica se o ganho superar o custo" — o curso não formaliza uma fórmula de ROI/payback, mas depois de estimar 2.1/2.2 (custo), o passo final é uma comparação simples `ROI = (retorno - custo) / custo` ou payback em meses frente aos R$ 3,19 milhões/ano de retorno; hoje o retorno é apresentado isoladamente. — ver `plano_projeto.md` (seção 7)

**3. Necessidade real de IA**
- [ ] **3.1 Discute alternativa de automação/regra determinística (4/5):** o Bloco B traz o teste "a lógica pode virar regras fixas (se-então)? O problema muda muito? Há dados históricos suficientes? Três "sim" seguidos = provavelmente um projeto de IA." O projeto já quantifica bem o descarte da Média Móvel (WAPE 23,74%, R$6,29M de perda), mas o raciocínio está diluído na seção 1 — isolar isso como um parágrafo/subseção dedicado deixaria o argumento mais defensável perante uma banca ou stakeholder de negócio. — ver `plano_projeto.md` (seção 1)

**7. Correção técnica**
- [ ] **7.1 Código executa do início ao fim sem erro (2/5):** a célula `df.columns` está posicionada antes da célula que cria a variável `df`, e seu output já mostra colunas de lag/rolling que só existem após o processamento — prova de execução fora de ordem. Isso não é conteúdo do curso, é disciplina básica de notebook: rodar "Restart & Run All" antes de considerar o notebook finalizado. — ver `notebook.ipynb` (célula entre "Célula 1: Setup" e "Célula 2: Carregamento dos Dados")

**8. Qualidade do código**
- [ ] **8.3 Organização em funções/seções (3/5):** isso não é conteúdo do curso (é engenharia de software, fora do escopo de "Redes Neurais Aplicadas a Negócios"), mas como dica prática: os blocos de treino de MLP/LSTM são reescritos quase idênticos em cada cenário (células 8, 9, 10) — fatorar isso numa função única de treino/avaliação reduziria a duplicação e facilitaria testar novas arquiteturas. — ver `notebook.ipynb` (células 8, 9, 10)

**9. Honestidade dos resultados**
- [ ] **9.1 Múltiplas execuções/seeds (1/5):** o Bloco A é direto — "cada comparação foi rodada com 3 sementes aleatórias diferentes (não uma vez só), para separar ganho real de sorte da rodada." O `plano_projeto.md` (seção 3) alega uma "Time Series Cross-Validation (4 Folds)" com WAPE 9,89% ±0,82%, mas nenhum arquivo do repositório contém `TimeSeriesSplit`, `KFold` ou laço de fold — o resultado real e reproduzível é um único split (WAPE 9,12%, célula 9). O mesmo padrão se repete em dois outros artefatos do repositório: `impacto_financeiro.csv` lista linhas ("SimpleRNN", "MLP Two-Stage") que não existem em nenhum código, e diverge nos valores da maioria das demais linhas frente ao notebook real (só o campeão bate); e `roteiro_apresentacao.md` (Slide 2) apresenta uma Feature Importance (XAI) com ordem e percentuais dos drivers que não correspondem à célula XAI real do notebook — o próprio pptx do aluno (Slide 4) traz os valores corretos, confirmando que a inconsistência está nos materiais de apresentação, não no código. Prioridade máxima: implementar de fato o `TimeSeriesSplit` de 4 folds descrito no plano (ou remover a alegação e regenerar `metricas.csv`/`impacto_financeiro.csv`/`roteiro_apresentacao.md`/pptx a partir de código real) e, na sequência, repetir com múltiplas seeds como fazem `01-deteccao-fraude.ipynb` e `09-score-credito.ipynb` (células 22-25), reportando média ± desvio padrão. — ver `notebook.ipynb`, `codigo.py`, `metricas.csv`, `impacto_financeiro.csv`, `roteiro_apresentacao.md` (Slide 2), `plano_projeto.md` (seção 3)
- [ ] **9.2 Seção de limitações presente (1/5):** não há material do curso especificamente sobre isso, mas é prática recomendada em qualquer projeto aplicado — adicionar uma seção explícita cobrindo dataset sintético, validação em split único (ver 9.1) e custos unitários fixos (R$3,00/un excesso, R$8,00/un ruptura) assumidos sem fonte declarada. — ver `notebook.ipynb` (célula markdown inicial) ou `plano_projeto.md`

## 8. Tópicos para o aluno revisar

- **Validação cruzada de séries temporais (TimeSeriesSplit)** (Bloco C — Design de Projetos de IA) — motivado por `plano_projeto.md` (seção 3) e `roteiro_apresentacao.md` (Slide 2): o projeto descreve e tabula uma validação de 4 folds cronológicos que não existe em nenhum código do repositório; vale revisitar como implementar e reportar `TimeSeriesSplit` de verdade antes de usá-lo como argumento de robustez.
- **ROI e viabilidade econômica de projetos de IA** (Bloco C / `templates_projetos_ia.md`, seção MLOps) — motivado pela ausência de qualquer estimativa de custo em `plano_projeto.md` (seção 7): o template pede explicitamente custo de dados/treino/infra vs. retorno, e essa parte ficou unilateral (só o retorno) no trabalho.
- **Reprodutibilidade e disciplina de execução de notebooks** (Bloco B/D) — motivado por `notebook.ipynb` (célula `df.columns`, execution_count=15 fora de ordem): revisar o hábito de "Restart & Run All" antes de considerar um notebook finalizado, para garantir execução sequencial sem erro.
- **Arquiteturas RNN/LSTM e ajuste de hiperparâmetros** (Aula 4 — CNN, RNN, LSTM, GAN e Autoencoders) — motivado por `notebook.ipynb` (células 7-10): a mesma arquitetura LSTM (64 unidades, Dropout 0.15, Dense 32) é reaproveitada em três cenários sem busca sistemática de hiperparâmetros, e mesmo assim perde para o LightGBM em todos eles — vale entender por que a rede neural não superou o ML tradicional neste problema tabular/painel.
