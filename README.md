# Classificação de Falhas Industriais com Machine Learning

[English version](README.en.md)

Projeto de Ciência de Dados aplicado à Engenharia Mecânica: classificação de condições operacionais associadas à ocorrência de falhas em máquinas, usando a base **AI4I 2020 Predictive Maintenance Dataset** (UCI Machine Learning Repository).

> **Importante:** a base é **sintética**, criada para simular condições industriais. Os resultados não representam medições reais de uma fábrica. O modelo **classifica** condições de operação; não prevê falhas com antecedência.

## Contexto
Em manutenção industrial, uma falha não detectada pode causar parada não planejada e dano ao equipamento, enquanto um alarme falso gera uma inspeção desnecessária. O desafio é detectar o máximo de falhas mantendo os alarmes falsos sob controle, num cenário em que as falhas são raras (3,39% das condições).

## Objetivos
- Classificar a ocorrência de falha (`Machine failure`) a partir de variáveis operacionais.
- Comparar Regressão Logística, Árvore de Decisão e Random Forest com uma referência mínima (DummyClassifier).
- Interpretar as variáveis mais importantes sob a ótica da Engenharia Mecânica.

## Dados
- **Fonte:** [AI4I 2020 Predictive Maintenance Dataset (UCI)](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- **Tamanho:** 10.000 condições, 14 colunas, sem valores ausentes nem duplicados.
- **Variáveis explicativas:** tipo de produto (L, M, H), temperatura do ar [K], temperatura do processo [K], rotação [rpm], torque [N·m] e desgaste da ferramenta [min].
- **Variáveis derivadas (física):** diferença de temperatura [K], potência [W] e esforço = desgaste × torque [min·N·m].
- **Alvo:** `Machine failure` (339 falhas, 3,39%).
- **Excluídas do modelo:** `UDI` e `Product ID` (identificadores) e TWF, HDF, PWF, OSF e RNF (modos de falha que compõem o alvo e causariam vazamento de dados).

![Distribuição das classes](figuras/distribuicao_classes.png)

## Tecnologias
Python 3.15 · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · JupyterLab · Git/GitHub

## Metodologia
O projeto segue o **CRISP-DM**:

1. **Entendimento do negócio:** falha não detectada é mais grave que alarme falso. Critério de sucesso definido antes dos experimentos: comparar modelos pela PR-AUC e escolher o limiar com o maior recall que mantenha precisão ≥ 0,5.
2. **Entendimento dos dados:** análise exploratória. As falhas seguem limiares físicos (zonas de dissipação de calor, potência e sobretensão), e não relações lineares.
3. **Preparação:** divisão estratificada 80/20 antes de qualquer ajuste; pré-processamento (one-hot em `Type`, padronização das numéricas) dentro de um `Pipeline`, para evitar vazamento.
4. **Modelagem:** validação cruzada estratificada (5 dobras) no treino; ajuste de hiperparâmetros com `GridSearchCV` para todos os modelos; comparação por validação cruzada **aninhada**, para evitar o viés de seleção.
5. **Avaliação:** limiar escolhido com previsões out-of-fold do treino; conjunto de teste usado uma única vez.
6. **Implantação:** limitada a esta documentação.

## Resultados

**Validação cruzada aninhada (treino):**

| Modelo | PR-AUC (média ± desvio) |
|---|---|
| Dummy | 0,034 ± 0,000 |
| Regressão Logística | 0,501 ± 0,031 |
| Árvore de Decisão | 0,892 ± 0,028 |
| Random Forest | 0,901 ± 0,022 |

**Teste (2000 condições, 68 falhas):**

| Modelo | Acurácia | Precisão | Recall | F1 | PR-AUC | Falhas detectadas | Alarmes falsos |
|---|---|---|---|---|---|---|---|
| Dummy | 0,966 | 0,000 | 0,000 | 0,000 | 0,034 | 0 | 0 |
| Regressão Logística | 0,966 | 0,508 | 0,485 | 0,496 | 0,464 | 33 | 32 |
| Árvore de Decisão | 0,934 | 0,333 | 0,941 | 0,492 | 0,871 | 64 | 128 |
| **Random Forest** | 0,966 | 0,500 | 0,882 | **0,638** | **0,896** | 60 | 60 |

A acurácia é a mesma (0,966) para o Dummy, que não detecta nenhuma falha, e para a Random Forest, que detecta 88%. Com falhas raras, a acurácia não distingue os modelos.

![Curva Precision-Recall](figuras/curva_precision_recall.png)

![Matrizes de confusão](figuras/matrizes_confusao.png)

**Classificação de cada condição do teste (desgaste × torque):**

![Classificação por modelo](figuras/classificacao_desgaste_torque.png)

**Importância das variáveis (Random Forest):**

![Importância das variáveis](figuras/importancia_variaveis.png)

## Conclusões
- **Melhor desempenho:** Random Forest, com o maior F1 (0,638) e a maior PR-AUC no teste (0,896), atendendo à precisão mínima de 0,5.
- **Mais falhas detectadas:** Árvore de Decisão (64 de 68), ao custo de 128 alarmes falsos e precisão de 0,333.
- **Variáveis mais importantes (permutation importance):** rotação, diferença de temperatura, esforço e potência, associadas aos modos de falha por dissipação de calor, sobretensão e potência.
- **Falhas não detectadas pela Random Forest:** 8, sendo 6 por desgaste da ferramenta (TWF) e 2 sem modo de falha registrado. Falhas por dissipação de calor, potência e sobretensão foram 100% detectadas no teste.
- **Associação não é causalidade:** as variáveis importantes coincidem com as regras do gerador sintético; isso não comprova mecanismos físicos.

## Limitações
- Base sintética, com regras de falha exatas: o desempenho em dados reais seria menor.
- Sem dimensão temporal: não há previsão com antecedência.
- Rótulos inconsistentes na base (18 condições com RNF sem falha; 9 falhas sem modo registrado).
- Falhas TWF pouco detectáveis: ocorrem num momento aleatório entre 200 e 240 min de desgaste.
- Teste com 68 falhas: cada falha a mais ou a menos muda o recall em cerca de 1,5 ponto percentual.
- Precisão mínima de 0,5 é um critério qualitativo, sem custos reais.

## O que seria necessário para uma implantação real
- Dados reais de sensores, com histórico temporal da mesma máquina, para prever falhas com antecedência.
- Custos reais de parada, inspeção e troca de ferramenta, para escolher o limiar por custo.
- Monitoramento contínuo do desempenho após a implantação.
- Para falhas por desgaste da ferramenta, uma política de troca preventiva seria mais adequada que um classificador.

## Estrutura do repositório
```
├── data/            # base baixada pelo script (não versionada)
├── figuras/         # gráficos usados neste README
├── notebooks/       # um notebook por etapa
│   ├── 01_compreensao_dados.ipynb
│   ├── 02_analise_exploratoria.ipynb
│   ├── 03_preparacao.ipynb
│   ├── 04_modelagem.ipynb
│   ├── 05_avaliacao.ipynb
│   ├── 06_interpretacao.ipynb
│   └── 07_conclusao.ipynb
├── src/             # código reutilizável
│   ├── carregar_dados.py
│   ├── preparacao.py
│   ├── modelos.py
│   ├── avaliacao.py
│   └── verificar_ambiente.py
└── requirements.txt
```

## Instalação e execução
Requisitos: Python 3.15 e Git.

```powershell
git clone https://github.com/aliceliriobotaci-creator/classificacao-falhas-industriais.git
cd classificacao-falhas-industriais
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src\verificar_ambiente.py
python src\carregar_dados.py
```

Depois, abra os notebooks em ordem (01 a 07) no VS Code ou no JupyterLab, com o ambiente `.venv` como kernel. Os comandos acima são para Windows (PowerShell); no Linux/macOS, a ativação do ambiente é `source .venv/bin/activate`.

## Autor
**Alice Lirio Botaci**: estudante de Engenharia Mecânica com foco em Ciência de Dados.

[LinkedIn](https://www.linkedin.com/in/alice-l-509a372a7) · [GitHub](https://github.com/aliceliriobotaci-creator)