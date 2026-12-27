# 🧭 Data Pilot — Painel Analítico de Vendas & Agente Conversacional com Tool Calling

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard%20%26%20Chat-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Gr%C3%A1ficos%20Interativos-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/python/)
[![OpenRouter](https://img.shields.io/badge/OpenRouter-Function%20Calling-6D28D9)](https://openrouter.ai/)
[![Pytest](https://img.shields.io/badge/Tests-Pytest%20Passing-10B981?logo=pytest&logoColor=white)](tests/test_data_pilot.py)

O **Data Pilot** é uma aplicação analítica em Python construída em arquitetura de camadas — **sem frameworks opacos de agentes** — que combina um **Painel Executivo de Vendas** em Streamlit + Plotly com um **Assistente Conversacional em Linguagem Natural** conectado ao **OpenRouter** via *Tool / Function Calling*.

> **Princípio Arquitetural Central:** *O Python calcula, a IA só explica.*
> Nenhum valor monetário, contagem ou percentual é estimado pelo modelo de linguagem. O LLM analisa a intenção da pergunta em português, escolhe autonomamente qual função Python chamar, recebe o JSON calculado com Pandas sobre a base limpa e apenas redige a resposta executiva — eliminando alucinações numéricas mesmo em modelos gratuitos (`openrouter/free`).

---

## 📸 Demonstração Visual (Paridade Numérica entre Painel e Chat)

### 1. Menu `📊 Painel de Vendas`
Exibe os 6 KPIs executivos filtráveis por categoria e período, além dos gráficos interativos de **Evolução da Receita Mensal** e **Top 5 Cidades que Mais Vendem**:

![Painel Executivo de Vendas do Data Pilot](assets/painel_vendas.png)

### 2. Menu `💬 Conversa com os Dados`
Os números retornados pelo chat batem **exatamente** com os do painel (`R$ 708.159,27` de receita concluída, `922` pedidos concluídos e `R$ 768,07` de ticket médio), com trilha expansível de **Auditoria Determinística** exibindo a função Python chamada e seus argumentos JSON:

![Conversa com os Dados e Auditoria de Ferramentas](assets/chat_conversa.png)

---

## 1. O Que o Data Pilot Faz e De Onde Vêm os Dados

### Origem e Engenharia dos Dados (`ETL`)
A base bruta [`data/raw/sales.csv`](data/raw/sales.csv) é gerada de forma `100%` determinística e auditável pelo script [`scripts/generate_raw_sales.py`](scripts/generate_raw_sales.py), simulando **1.248 registros operacionais** de um e-commerce brasileiro ao longo dos 12 meses de `2025` (`5` categorias de produtos, `10` capitais/cidades e `210` clientes cadastrados).

Para reproduzir desafios reais de engenharia de dados, a planilha bruta contém inconsistências intencionais tratadas pela camada [`src/data_pipeline.py`](src/data_pipeline.py):
- **Padronização de Datas Heterogêneas:** Converte registros misturados nos formatos `YYYY-MM-DD`, `DD/MM/YYYY` e `YYYY/MM/DD`.
- **Normalização de Status, Cidades e Categorias:** Unifica variações de caixa, espaços e sinônimos (`concluido`, `Concluído`, `FINALIZADO`, `entregue` → `concluido`; `Cancelado`, `estornado` → `cancelado`; `Pendente`, `aguardando pagamento` → `pendente`).
- **Remoção de Duplicatas:** Elimina `48` pedidos duplicados de reenvio, consolidando **`1.200` pedidos únicos** (`922` concluídos, `150` cancelados e `128` pendentes).
- **Cálculo Determinístico e Persistência no Padrão Brasileiro:** Cria a coluna `receita = quantidade * preco_unitario` e salva [`data/processed/sales_clean.csv`](data/processed/sales_clean.csv) utilizando **`;` como separador de colunas e `,` como separador decimal**, lendo o arquivo processado exatamente sob a mesma convenção (`pd.read_csv(..., sep=";", decimal=",")`).

---

## 2. Arquitetura em Camadas e Ferramentas do Agente

```text
.
├── app.py                         # Interface Streamlit em 2 menus (Painel Plotly + Chat IA)
├── .streamlit/
│   └── config.toml                # Tema visual corporativo da aplicação
├── assets/
│   ├── painel_vendas.png          # Print validado do Painel Executivo
│   └── chat_conversa.png          # Print validado do Chat com Auditoria de Tool Calling
├── data/
│   ├── raw/sales.csv              # Planilha bruta com anomalias operacionais (1.248 linhas)
│   └── processed/sales_clean.csv  # Base limpa salva com ';' e decimal ',' (1.200 pedidos únicos)
├── scripts/
│   └── generate_raw_sales.py      # Gerador determinístico (seed=42) da base bruta
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py           # Camada 1: Limpeza, deduplicação e persistência em Pandas
│   ├── metrics.py                 # Camada 2: Funções puras de negócio (sempre sobre concluídos)
│   ├── tools.py                   # Camada 3: Catálogo JSON Schema (10 ferramentas) e dispatcher
│   └── agent.py                   # Camada 4: Cliente HTTP OpenRouter (Tool Calling sem frameworks)
├── tests/
│   └── test_data_pilot.py         # Suíte Pytest validando ETL, métricas, paridade e Tool Calling
├── .env.example                   # Modelo de configuração de ambiente (sem chaves sensíveis)
├── .gitignore                     # Bloqueio estrito do arquivo .env e caches locais
└── requirements.txt               # Dependências enxutas do projeto
```

### Catálogo de Ferramentas Disponíveis para o Modelo (`src/tools.py`)
Tanto o Painel quanto o Agente invocam as **mesmas funções Python** de [`src/metrics.py`](src/metrics.py):

| Ferramenta (`function.name`) | Regra de Negócio Calculada pelo Python | Parâmetros Aceitos |
| :--- | :--- | :--- |
| `calcular_receita_total` | Soma da receita exclusivamente sobre pedidos `concluido` (`R$ 708.159,27` global). | `categoria`, `data_inicio`, `data_fim` |
| `contar_pedidos_concluidos` | Total de pedidos `concluido` (`922`) e unidades vendidas (`1.951`). | `categoria`, `data_inicio`, `data_fim` |
| `calcular_ticket_medio` | Receita concluída dividida pelos pedidos concluídos (`R$ 768,07` global). | `categoria`, `data_inicio`, `data_fim` |
| `contar_clientes_unicos` | Clientes distintos com compras concluídas (`205` clientes). | `categoria`, `data_inicio`, `data_fim` |
| `calcular_taxa_cancelamento` | Percentual de pedidos `cancelado` sobre o total de pedidos no recorte (`12,50%`). | `categoria`, `data_inicio`, `data_fim` |
| `calcular_receita_mensal` | Série temporal `YYYY-MM` de receita/pedidos concluídos e identificação do melhor mês. | `categoria`, `data_inicio`, `data_fim` |
| **`calcular_receita_media_por_cliente`** | **[Evolução 1]** Receita média por cliente único / ARPU (`R$ 3.454,44` global). | `categoria`, `data_inicio`, `data_fim` |
| **`listar_top_cidades_vendas`** | **[Evolução 2]** Ranking das Top `N` cidades por receita concluída e participação `%`. | `top_n`, `categoria`, `data_inicio`, `data_fim` |
| **`analisar_desempenho_periodo`** | **[Evolução 3]** Balanço executivo completo dentro de um intervalo obrigatório de datas. | `data_inicio`*, `data_fim`*, `categoria` |
| **`comparar_receita_por_categoria`** | **[Evolução 3]** Ranking comparativo entre todas as categorias de produto. | `data_inicio`, `data_fim` |

---

## 3. Melhorias e Evoluções Implementadas

Implementamos **todos os 4 caminhos de evolução** sugeridos no desafio:

1. **Nova Métrica de Negócio (`Receita Média por Cliente / ARPU`):** Adicionada em [`src/metrics.py`](src/metrics.py), exibida como card dedicado no Painel (`R$ 3.454,44`) e exposta ao chat via ferramenta `calcular_receita_media_por_cliente` com descrição desambiguada em relação ao `calcular_ticket_medio`.
2. **Novo Gráfico no Painel (`Top 5 Cidades que Mais Vendem`):** Gráfico horizontal interativo em Plotly exibindo receita, participação percentual e volume de pedidos por cidade (liderado por *São Paulo* com `R$ 176.501,33` — `24,92%`), sincronizado com a ferramenta `listar_top_cidades_vendas`.
3. **Nova Intenção Parametrizada por Período de Datas e Categoria:** Ferramenta `analisar_desempenho_periodo` com parâmetros estruturados (`data_inicio`, `data_fim`, `categoria`), permitindo consultas complexas como *"Analise o desempenho da categoria Eletrônicos entre 2025-01-01 e 2025-03-31"* (`R$ 31.462,66` em `46` pedidos concluídos).
4. **Engenharia de Portfólio, Auditoria Transparente e Testes Automatizados:**
   - Painel expansível **🔍 Auditoria Determinística** em cada mensagem do chat exibindo o JSON exato da ferramenta Python acionada.
   - Retentativa automática com *backoff* exponencial para lidar com oscilações de provedores gratuitos do `openrouter/free`, acompanhada de **Modo Demonstração Local** opcional para testes offline/CI sem chave de API.
   - Suíte completa de testes unitários e de integração em [`tests/test_data_pilot.py`](tests/test_data_pilot.py).

---

## 4. Como Instalar, Configurar o `.env` e Rodar o App

### Passo 1 — Clonar o repositório e criar o ambiente virtual
```bash
git clone https://github.com/AlyssonFogace/agente.git
cd agente

python -m venv .venv
# No Windows (PowerShell):
.venv\Scripts\Activate.ps1
# No Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### Passo 2 — Configurar as variáveis de ambiente (`.env`)
Crie uma conta gratuita em [OpenRouter](https://openrouter.ai/), gere uma chave em **Keys** e copie o arquivo `.env.example` para `.env` (o arquivo `.env` já está protegido no [`.gitignore`](.gitignore) e nunca é versionado):

```bash
# Linux / macOS:
cp .env.example .env

# Windows (PowerShell):
Copy-Item .env.example .env
```

Edite o arquivo `.env` com a sua chave:
```env
OPENROUTER_API_KEY=sk-or-v1-sua_chave_real_aqui
OPENROUTER_MODEL=openrouter/free
```
> *Observação:* Caso queira testar outro modelo no OpenRouter, certifique-se de escolher um modelo compatível com **Tool Calling / Function Calling**. Você também pode testar imediatamente todas as ferramentas sem chave ativando o interruptor **Modo Demonstração Local** na barra lateral.

### Passo 3 — (Opcional) Reexecutar o pipeline ETL e os testes automatizados
```bash
python scripts/generate_raw_sales.py
python -m src.data_pipeline
pytest -v
```

### Passo 4 — Iniciar a aplicação com Streamlit
Execute sempre com `streamlit run` (e **não** com `python app.py`):
```bash
streamlit run app.py
```
A aplicação abrirá automaticamente no navegador em `http://localhost:8501`.
