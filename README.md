# P4Security

![Python](https://img.shields.io/badge/Python-3.15%2B-3776AB?style=flat-square&logo=python&logoColor=white) ![LightGBM](https://img.shields.io/badge/LightGBM-4.x-02569B?style=flat-square) ![SciPy HiGHS](https://img.shields.io/badge/Solver-SciPy%20%2F%20HiGHS-8CAAE6?style=flat-square&logo=scipy&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) ![Plotly](https://img.shields.io/badge/Plotly-5.x-3F4F75?style=flat-square&logo=plotly&logoColor=white) ![SQLite](https://img.shields.io/badge/SQLite-Despachos-003B57?style=flat-square&logo=sqlite&logoColor=white)

Sistema preditivo e prescritivo de apoio à alocação preventiva de viaturas da Polícia Rodoviária Federal (PRF) nos corredores federais de **DF, GO e MG**.

O projeto combina modelagem de risco espaço-temporal (**LightGBM**) com otimização matemática (**p-medianas via HiGHS / SciPy**) em uma aplicação interativa (**Streamlit**) com persistência de despachos em **SQLite** e pipeline de retreinamento versionado.

---

## Visão Geral da Arquitetura

```mermaid
flowchart LR
    A[Dados Brutos PRF<br/>CSV 2023-2026] --> B[ETL e Deduplicação<br/>id + pesid]
    B --> C[Engenharia de Features<br/>Trechos 5 km x Turnos 6h]
    C --> D[LightGBM<br/>Probabilidade de Sinistro]
    D --> E[Otimização p-medianas<br/>scipy.optimize.milp / HiGHS]
    E --> F[Aplicação Streamlit<br/>Mapa, Despacho e KPIs]
    F --> G[(SQLite<br/>data/despachos.db)]
    F --> H[Pipeline de Retreinamento<br/>Versionamento em models/]
```

---

## Interface Operacional

### Visão geral e indicadores do cenário

![Tela inicial do P4Security com parâmetros de cenário, KPIs e comparativo de alocação](docs/tela_inicial.png)

### Mapa de criticidade e atribuição de bases

![Mapa de pontos críticos e posicionamento das viaturas](docs/mapa.png)

### Central de recomendações e despacho

![Central de recomendações com status de delegação e resumo das bases](docs/menu_viaturas.png)

---

## Principais Resultados Validados

* **Qualidade da base:** `52.389` sinistros únicos após remoção de `318.944` registros duplicados (chave composta por evento e pessoa envolvida: `id` + `pesid`).
* **Validação temporal (Jan–Out/2026):**
  * **ROC-AUC:** `0.7985`
  * **PR-AUC:** `0.0361` (baseline aleatório: `0.0052` — ganho de aproximadamente **7x** sobre o acaso em um evento raro com incidência de `0,516%` por janela)
  * **Captura Top 5%:** `35,65%` dos sinistros reais concentrados nos 5% de trechos/turnos mais críticos
  * **Captura Top 10%:** `48,01%` dos sinistros reais em apenas 10% da malha/tempo
* **Descoberta operacional (Datas festivas / Fim de ano):**
  * A participação de sinistros associados à ingestão de álcool sobe para **`10,52%`** em datas festivas, contra **`5,42%`** no restante do ano.
* **Exemplo de otimização (DF | 26/12/2025 | Turno 3 | 4 viaturas | Modo UOP):**
  * Status do solver HiGHS: `OPTIMAL`
  * Distância média ponderada pelo risco: `16,33 km`
  * Tempo médio estimado de resposta (80 km/h): `12,2 min`
  * Cobertura distribuída nos 4 eixos principais (`BR-070`, `BR-020`, `BR-060` e `BR-040`).

---

## Análise Exploratória (DF, GO e MG)

### Distribuição temporal e sazonalidade

![Concentração de Sinistros: Dia da Semana vs Hora do Dia](docs/heatmap_sisnistros.png)

![Sinistros por Mês (Jan-Out: 2023 a 2026) - DF, GO e MG](docs/sinistros_por_mes.png)

### Criticidade espacial por trecho de 5 km

![Top 20 Trechos de 5 km por Criticidade Total (2023 - Out/2026)](docs/top20_trechos.png)

![Mapa de Criticidade por Trecho de 5 km (DF, GO e MG)](docs/trechos_criticos_5km.jpg)

---

## Avaliação do Modelo (Validação Jan–Out/2026)

![Curva Precision-Recall](docs/curva_precision_recall.png)

![Curva ROC](docs/curva_roc.png)

![Curva de Captura Top-K](docs/captura_topk.png)

---

## Funcionalidades da Aplicação

* **Simulação por cenário:** seleção de UF (`DF`, `GO`, `MG`), data, turno de 6 horas, modo de baseamento (`UOP` ou `Patrulhamento avançado em trechos de 5 km`) e quantidade livre de viaturas disponíveis (com alocação automática de reforço proporcional ao risco quando há mais viaturas do que bases distintas).
* **Visualização geoespacial:** renderização interativa dos trechos críticos coloridos por probabilidade de sinistro, bases selecionadas pelo solver e linhas de atribuição base-trecho.
* **Registro de despachos com persistência:** controle do status de cada base (`Pendente` ou `Viatura delegada`) persistido em SQLite (`data/despachos.db`), com indicador de progresso e histórico de operações.
* **Comparativo com baseline fixo:** avaliação da alocação otimizada (HiGHS) frente a uma alocação fixa baseada apenas em histórico simples.
* **Exportação:** download em CSV das atribuições base-trecho do turno.
* **Versionamento e retreinamento:** exibição da versão ativa do modelo, data/hora do último treinamento e data de corte dos dados, com suporte a upload de novos CSVs da PRF e execução do pipeline de retreinamento.

---

## Estrutura do Projeto

```text
P4Security/
├── .streamlit/
│   └── config.toml                  # Configuração de tema e layout da aplicação
├── app/
│   └── dashboard.py                 # Interface interativa em Streamlit
├── data/
│   └── despachos.db                 # Banco SQLite de despachos (gerado em execução)
├── dados_brutos/                    # CSVs originais da PRF
├── dados_tratados/                  # Bases limpas e feature store em Parquet
├── docs/                            # Gráficos, mapas e capturas da interface
│   ├── captura_topk.png
│   ├── curva_precision_recall.png
│   ├── curva_roc.png
│   ├── heatmap_sisnistros.png
│   ├── mapa.png
│   ├── menu_viaturas.png
│   ├── sinistros_por_mes.png
│   ├── tela_inicial.png
│   ├── top20_trechos.png
│   └── trechos_criticos_5km.jpg
├── models/
│   ├── lgbm_risco_prf.joblib        # Modelo LightGBM treinado
│   ├── metadados_modelo.json        # Versão, métricas, features e data de corte
│   ├── estado_atual_trechos.parquet # Snapshot mais recente para inferência
│   └── historico/                   # Cópias versionadas de modelos anteriores
├── relatorios/                      # Saídas CSV/HTML de análises e simulações
├── src/
│   ├── 01_etl.py                    # Extração, limpeza e deduplicação
│   ├── 02_features.py               # Matriz espaço-temporal (5 km x 6h)
│   ├── modelagem.py                 # Treinamento e validação do LightGBM
│   ├── otimizacao.py                # Inferência e p-medianas (HiGHS / SciPy)
│   ├── db_despachos.py              # Persistência SQLite dos despachos
│   └── retreinar_pipeline.py        # Orquestrador de retreinamento e versionamento
├── requirements.txt                 # Dependências do ambiente Python
└── README.md
```

---

## Como Executar

### 1. Pré-requisitos e instalação

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

> **Nota sobre o solver:** a otimização utiliza `scipy.optimize.milp` (motor **HiGHS**), garantindo compatibilidade nativa com versões recentes do Python (incluindo Python 3.15+) sem depender do pacote `ortools`.

### 2. Executar o pipeline de dados e modelagem (opcional se `models/` já existir)

```bash
python src/retreinar_pipeline.py
```

### 3. Executar a otimização via terminal (teste rápido)

```bash
python src/otimizacao.py
```

### 4. Iniciar a aplicação

```bash
streamlit run app/dashboard.py
```

---

## Metodologia

1. **Deduplicação rigorosa:** bases abertas da PRF são registradas em nível de pessoa/veículo por ocorrência; a deduplicação evita inflar contagens de sinistros graves.
2. **Prevenção de vazamento de dados (*data leakage*):** todas as taxas históricas de risco por trecho/turno são calculadas exclusivamente com informações anteriores à janela prevista (`shift(1)`).
3. **Otimização p-medianas ponderada:** para cada cenário, o solver minimiza a soma de $w_i \cdot d_{ij} \cdot x_{ij}$, onde $w_i$ é a probabilidade prevista pelo LightGBM no trecho $i$ e $d_{ij}$ é a distância viária aproximada (Haversine com fator de tortuosidade `1.25`).