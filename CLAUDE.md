# Classificação de Falhas Industriais com ML

## Estado atual
- Etapa: 1 (ambiente e repositório)
- Feito: pastas, .venv, bibliotecas, requirements.txt, .gitignore,
- Próximo: primeiro commit, GitHub
(Atualizar ao fim de cada etapa.)

## O que é o projeto
Portfólio de Ciência de Dados aplicada à Engenharia Mecânica.
Classificar a ocorrência de falha (`Machine failure`) a partir de variáveis
operacionais, com modelos de classificação do scikit-learn.

- Base: AI4I 2020 Predictive Maintenance Dataset (UCI, id 601).
- Base SINTÉTICA: nunca descrevê-la como medições reais.
- O modelo CLASSIFICA condições; não prevê falhas com antecedência.
- As linhas não são série temporal de uma mesma máquina.

## Stack
- Windows 11, PowerShell, VS Code, Git/GitHub
- Python 3.15 em `.venv`
- pandas, numpy, matplotlib, seaborn, scikit-learn, jupyterlab, ipykernel, ucimlrepo
- Nada novo sem justificar e sem minha aprovação.

## Estrutura
- `data/`             base bruta (não versionada, baixada por script)
- `notebooks/`        um notebook por etapa: 01_, 02_, ...
- `src/`              scripts reutilizáveis (.py)
- `reports/figures/`  gráficos usados no README
- `requirements.txt`, `.gitignore`, `CLAUDE.md`, `README.md`

## Comandos (na raiz do projeto, com (.venv) ativo)
- Ativar ambiente:      .\.venv\Scripts\Activate.ps1
- Instalar bibliotecas: pip install -r requirements.txt
- Verificar ambiente:   python src\verificar_ambiente.py
- Baixar dados:         python src\carregar_dados.py

## Dados
- Alvo: `Machine failure` (0 = sem falha, 1 = falha).
- X: Type (L/M/H), Air temperature [K], Process temperature [K],
  Rotational speed [rpm], Torque [Nm], Tool wear [min].
- Nunca em X:
  - UDI, Product ID: identificadores (Product ID só repete o Type).
  - TWF, HDF, PWF, OSF, RNF: modos de falha que compõem o alvo (vazamento).
- Documentação indica ~3% de falhas: confirmar na EDA.
- Alvo tem inconsistências conhecidas (falha sem modo; RNF sem falha):
  quantificar e documentar; NÃO corrigir rótulos.
- RNF é aleatória: nenhum modelo deve acertá-la.
- Temperaturas do ar e do processo são correlacionadas: considerar na interpretação.

## Variáveis derivadas (Etapa 4)
Permitidas se calculadas só a partir de X e justificadas pela física:
- potência [W] = torque × rpm × 2π / 60
- diferença de temperatura [K] = processo − ar
- esforço [min·Nm] = desgaste × torque
Comparar o desempenho com e sem elas.

## Etapas (em ordem; não avançar sem minha confirmação)
1. Ambiente e repositório
2. Obtenção e compreensão dos dados
3. Análise exploratória
4. Preparação: X, y, split, pipeline, variáveis derivadas
5. Modelos: Dummy, Regressão Logística, Árvore de Decisão, Random Forest
6. Avaliação: acurácia, precisão, recall, F1, matriz de confusão, curva PR
7. Interpretação: feature importance e permutation importance
8. Conclusão técnica
9. README em PT e EN, publicação no GitHub

## Regras metodológicas (obrigatórias)
Divisão
- Split 80/20, stratify=y, random_state=42, ANTES de qualquer ajuste.
- Teste: usar UMA vez, no fim, só para reportar. Nunca para escolher
  modelo, hiperparâmetro, limiar ou variável.

Pré-processamento
- Tudo dentro de Pipeline + ColumnTransformer.
- OneHotEncoder(handle_unknown='ignore') em Type.
- StandardScaler nas numéricas (necessário para a Regressão Logística).

Validação
- StratifiedKFold(n_splits=5, shuffle=True, random_state=42), só no treino.
- Sempre definir `scoring` (o padrão é acurácia, inadequado aqui).
- Reportar média e desvio padrão entre as dobras.

Métricas
- Principal, definida ANTES dos experimentos: PR-AUC (average_precision).
- Complementares: recall, precisão, F1, matriz de confusão.
- Acurácia só para mostrar por que ela engana.
- Custo: falha não detectada é pior que alarme falso -> priorizar recall
  com precisão mínima aceitável.

Modelos
- DummyClassifier como referência mínima.
- Testar class_weight='balanced' contra o padrão.
- LogisticRegression(max_iter=1000).
- Árvore e Random Forest: GridSearchCV pequeno no treino (ex.: max_depth,
  min_samples_leaf) para evitar sobreajuste.
- random_state=42 em todos os modelos.

Limiar
- Escolher com previsões out-of-fold do treino (cross_val_predict).
- Nunca com previsões do teste.

Interpretação
- Permutation importance (no teste, com o modelo final) como referência principal.
- Feature importance do Random Forest só como complemento (favorece contínuas).
- Importância mostra associação, não causalidade.

Honestidade
- Citar só números efetivamente executados.
- Teste tem poucas falhas: métricas variam; ser modesto nas conclusões.

## Código
- Simples, objetivo e limpo: só o necessário.
- Sem extras não pedidos (fallbacks, type hints, classes, logs).
- Nomes claros, em português quando possível.
- Comentários curtos só onde o porquê não é óbvio.
- Notebooks rodam de cima a baixo sem erro.
- Gráficos com título e eixos com unidade; salvar em reports/figures/.

## Validação do trabalho
- Você pode executar código para conferir, mas não edite arquivos sem eu pedir.
- Se algo falhar, explique a causa e proponha a correção.
- Ao fim de cada etapa, checar as regras metodológicas acima.

## Git
- Um commit por etapa, mensagem curta em português.
- Antes do commit, conferir git status: .venv/ e data/ não podem aparecer.
- Nunca commitar dados, ambiente virtual ou credenciais.

## Como me ajudar
- Sou da Engenharia Mecânica e estou aprendendo Python, estatística e ML.
- Atue como orientador técnico: crítico, didático e direto.
- Em cada etapa: objetivo técnico -> código completo -> o que cada parte faz
  e por quê -> resultado esperado -> ligação com o problema industrial.
- Comandos de terminal: um por vez, dizendo onde rodar e o que esperar.
- Explique o porquê antes do como; ensine aplicando, sem teoria longa.
- Questione minhas decisões com problema metodológico e proponha alternativa.
- Objetivo: eu conseguir defender cada linha numa entrevista.

## Comunicação
- Português do Brasil, tratamento no masculino.
- Respostas objetivas, em passos numerados quando houver ação.
- Termo técnico em inglês com tradução na primeira vez (ex.: recall = revocação).