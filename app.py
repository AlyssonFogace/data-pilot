"""Aplicação Web Interativa Data Pilot — Painel de Vendas & Agente Conversacional com Tool Calling.

Execute sempre via Streamlit:
    streamlit run app.py
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from scripts.generate_raw_sales import generate_raw_dataset
from src.agent import (
    DEFAULT_OPENROUTER_MODEL,
    AgentResponse,
    ask_openrouter_agent,
    is_api_key_configured,
    run_local_demo_router,
)
from src.data_pipeline import DEFAULT_CLEAN_PATH, DEFAULT_RAW_PATH, load_clean_sales, prepare_sales_data
from src.metrics import (
    calcular_receita_media_por_cliente,
    calcular_receita_mensal,
    calcular_receita_total,
    calcular_taxa_cancelamento,
    calcular_ticket_medio,
    comparar_receita_por_categoria,
    contar_clientes_unicos,
    contar_pedidos_concluidos,
    format_brl,
    listar_top_cidades_vendas,
)
from src.tools import TOOLS_SCHEMA

load_dotenv()

st.set_page_config(
    page_title="Data Pilot | Painel & IA de Vendas",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 14px 18px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        div[data-testid="stMetricLabel"] > div {
            font-weight: 600;
            color: #475569;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F172A;
        }
        .rule-banner {
            background: linear-gradient(90deg, #EFF6FF 0%, #F8FAFC 100%);
            border-left: 4px solid #0F52BA;
            padding: 10px 16px;
            border-radius: 8px;
            margin-bottom: 16px;
            font-size: 0.94rem;
            color: #1E293B;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Preparando e carregando base limpa de vendas...")
def get_sales_dataframe() -> pd.DataFrame:
    """Garante que a base bruta e a base limpa (``;`` e ``,``) existam e retorna o DataFrame pronto."""
    if not DEFAULT_RAW_PATH.exists():
        generate_raw_dataset(DEFAULT_RAW_PATH)
    if not DEFAULT_CLEAN_PATH.exists():
        prepare_sales_data(raw_path=DEFAULT_RAW_PATH, clean_path=DEFAULT_CLEAN_PATH)
    return load_clean_sales(clean_path=DEFAULT_CLEAN_PATH, raw_path=DEFAULT_RAW_PATH)


def build_monthly_revenue_chart(serie_mensal: list[dict]) -> go.Figure:
    """Constrói gráfico interativo Plotly da evolução mensal de receita concluída."""
    df_m = pd.DataFrame(serie_mensal)
    fig = go.Figure()
    if not df_m.empty:
        fig.add_trace(
            go.Bar(
                x=df_m["ano_mes"],
                y=df_m["receita"],
                name="Receita Mensal",
                marker_color="#0F52BA",
                marker_line_width=0,
                opacity=0.88,
                customdata=df_m[["receita_formatada", "pedidos_concluidos"]],
                hovertemplate=(
                    "<b>Mês %{x}</b><br>"
                    "Receita: %{customdata[0]}<br>"
                    "Pedidos concluídos: %{customdata[1]}<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df_m["ano_mes"],
                y=df_m["receita"],
                mode="lines+markers",
                name="Tendência",
                line={"color": "#F59E0B", "width": 3},
                marker={"size": 7, "color": "#D97706"},
                hoverinfo="skip",
            )
        )

    fig.update_layout(
        title="Evolução da Receita Mensal (Pedidos Concluídos)",
        xaxis_title="Mês (2025)",
        yaxis_title="Receita (R$)",
        yaxis_tickprefix="R$ ",
        yaxis_tickformat=",.0f",
        template="plotly_white",
        height=365,
        margin={"l": 20, "r": 20, "t": 44, "b": 55},
        legend={"orientation": "h", "yanchor": "top", "y": -0.20, "xanchor": "center", "x": 0.5},
    )
    return fig


def build_top_cities_chart(ranking_cidades: list[dict]) -> go.Figure:
    """[Evolução 2] Constrói gráfico horizontal Plotly das Top 5 Cidades que mais vendem."""
    df_c = pd.DataFrame(ranking_cidades)
    fig = go.Figure()
    if not df_c.empty:
        df_c = df_c.sort_values("receita", ascending=True)
        fig.add_trace(
            go.Bar(
                x=df_c["receita"],
                y=df_c["cidade"],
                orientation="h",
                marker_color="#0EA5E9",
                text=[f"{r} ({p}%)" for r, p in zip(df_c["receita_formatada"], df_c["participacao_pct"])],
                textposition="auto",
                customdata=df_c[["pedidos_concluidos", "clientes_unicos"]],
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Receita: R$ %{x:,.2f}<br>"
                    "Pedidos concluídos: %{customdata[0]}<br>"
                    "Clientes únicos: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Top 5 Cidades que Mais Vendem (Receita Concluída)",
        xaxis_title="Receita (R$)",
        yaxis_title="",
        xaxis_tickprefix="R$ ",
        xaxis_tickformat=",.0f",
        template="plotly_white",
        height=365,
        margin={"l": 20, "r": 20, "t": 44, "b": 35},
    )
    return fig


def render_dashboard_page(df: pd.DataFrame) -> None:
    """Renderiza o Menu 1: Painel Executivo de Vendas com cards, filtros e gráficos Plotly."""
    st.title("📊 Data Pilot — Painel Executivo de Vendas")
    st.markdown(
        '<div class="rule-banner">'
        "<b>Arquitetura Determinística:</b> Todas as métricas de vendas consideram exclusivamente "
        "<b>pedidos concluídos</b> a partir de <code>data/processed/sales_clean.csv</code> "
        "(separador <code>;</code> e decimal <code>,</code>). Os mesmos cálculos alimentam o Agente IA."
        "</div>",
        unsafe_allow_html=True,
    )

    categorias_opcoes = ["Todas as Categorias", *sorted(df["categoria"].unique().tolist())]
    min_dt = df["data"].min().date()
    max_dt = df["data"].max().date()

    col_f1, col_f2, col_f3 = st.columns([2.2, 1.4, 1.4])
    with col_f1:
        selected_cat_ui = st.selectbox("Filtrar por Categoria", options=categorias_opcoes, index=0)
    with col_f2:
        dt_start: date = st.date_input("Data Inicial", value=min_dt, min_value=min_dt, max_value=max_dt)
    with col_f3:
        dt_end: date = st.date_input("Data Final", value=max_dt, min_value=min_dt, max_value=max_dt)

    cat_arg = None if selected_cat_ui == "Todas as Categorias" else selected_cat_ui
    start_arg = dt_start.strftime("%Y-%m-%d")
    end_arg = dt_end.strftime("%Y-%m-%d")

    rec = calcular_receita_total(df, categoria=cat_arg, data_inicio=start_arg, data_fim=end_arg)
    ped = contar_pedidos_concluidos(df, categoria=cat_arg, data_inicio=start_arg, data_fim=end_arg)
    tkt = calcular_ticket_medio(df, categoria=cat_arg, data_inicio=start_arg, data_fim=end_arg)
    cli = contar_clientes_unicos(df, categoria=cat_arg, data_inicio=start_arg, data_fim=end_arg)
    arpu = calcular_receita_media_por_cliente(df, categoria=cat_arg, data_inicio=start_arg, data_fim=end_arg)
    canc = calcular_taxa_cancelamento(df, categoria=cat_arg, data_inicio=start_arg, data_fim=end_arg)

    row1_c1, row1_c2, row1_c3 = st.columns(3)
    row1_c1.metric("Receita Total (Concluídos)", rec["receita_formatada"])
    row1_c2.metric("Pedidos Concluídos", f"{ped['pedidos_concluidos']:,}".replace(",", "."))
    row1_c3.metric("Ticket Médio", tkt["ticket_medio_formatado"])

    row2_c1, row2_c2, row2_c3 = st.columns(3)
    row2_c1.metric("Clientes Únicos", f"{cli['clientes_unicos']:,}".replace(",", "."))
    row2_c2.metric(
        "Receita Média por Cliente",
        arpu["receita_media_formatada"],
        help="Evolução 1: ARPU sobre pedidos concluídos",
    )
    row2_c3.metric("Taxa de Cancelamento", canc["taxa_cancelamento_formatada"])

    st.markdown("")
    mensal = calcular_receita_mensal(df, categoria=cat_arg, data_inicio=start_arg, data_fim=end_arg)
    cidades = listar_top_cidades_vendas(df, top_n=5, categoria=cat_arg, data_inicio=start_arg, data_fim=end_arg)

    g1, g2 = st.columns([1.25, 1.0])
    with g1:
        st.plotly_chart(build_monthly_revenue_chart(mensal["serie_mensal"]), use_container_width=True)
    with g2:
        st.plotly_chart(build_top_cities_chart(cidades["ranking"]), use_container_width=True)

    with st.expander("📋 Desempenho Detalhado por Categoria de Produto", expanded=True):
        comp = comparar_receita_por_categoria(df, data_inicio=start_arg, data_fim=end_arg)
        if comp["categorias"]:
            df_cat = pd.DataFrame(comp["categorias"])[
                [
                    "categoria",
                    "receita_formatada",
                    "participacao_pct",
                    "pedidos_concluidos",
                    "ticket_medio_formatado",
                    "clientes_unicos",
                ]
            ].rename(
                columns={
                    "categoria": "Categoria",
                    "receita_formatada": "Receita Concluída",
                    "participacao_pct": "Participação (%)",
                    "pedidos_concluidos": "Pedidos Concluídos",
                    "ticket_medio_formatado": "Ticket Médio",
                    "clientes_unicos": "Clientes Únicos",
                }
            )
            st.dataframe(df_cat, use_container_width=True, hide_index=True)
        else:
            st.info("Nenhum pedido concluído encontrado para o período selecionado.")


def _render_tool_audit(tool_calls: list[dict]) -> None:
    if not tool_calls:
        return
    with st.expander(f"🔍 Auditoria Determinística ({len(tool_calls)} ferramenta(s) Python executada(s))"):
        for idx, tc in enumerate(tool_calls, start=1):
            st.markdown(f"**{idx}. Função chamada:** `{tc['tool_name']}`")
            st.json({"argumentos": tc["arguments"], "retorno_python": tc["output"]})


def _process_chat_question(
    question: str,
    df: pd.DataFrame,
    use_demo_mode: bool,
    api_key: str,
    model_name: str,
) -> None:
    st.session_state.chat_messages.append({"role": "user", "content": question, "tools": []})

    if use_demo_mode:
        resp: AgentResponse = run_local_demo_router(question, df)
    else:
        history_pairs = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.chat_messages[:-1]
        ]
        resp = ask_openrouter_agent(
            user_question=question,
            df=df,
            chat_history=history_pairs,
            api_key=api_key,
            model=model_name,
        )

    serialized_tools = [
        {"tool_name": t.tool_name, "arguments": t.arguments, "output": t.output}
        for t in resp.tool_calls
    ]
    st.session_state.chat_messages.append({
        "role": "assistant",
        "content": resp.answer,
        "model": resp.model_used,
        "tools": serialized_tools,
    })


def render_chat_page(
    df: pd.DataFrame,
    use_demo_mode: bool,
    api_key: str,
    model_name: str,
) -> None:
    """Renderiza o Menu 2: Conversa com os Dados via Tool Calling."""
    st.title("💬 Conversa com os Dados — Agente Data Pilot")
    st.markdown(
        '<div class="rule-banner">'
        "<b>Regra de Ouro:</b> O Python calcula, a IA só explica. O modelo seleciona autonomamente "
        f"entre <b>{len(TOOLS_SCHEMA)} ferramentas de negócio</b> e responde apenas com valores reais da base."
        "</div>",
        unsafe_allow_html=True,
    )

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": (
                    "Olá! Sou o **Data Pilot**. Pergunte em português sobre faturamento, pedidos concluídos, "
                    "ticket médio, clientes únicos, receita média por cliente, taxa de cancelamento, "
                    "ranking das 5 cidades que mais vendem ou análises por categoria e período de datas."
                ),
                "model": "sistema",
                "tools": [],
            }
        ]

    st.caption("Sugestões rápidas para testar as ferramentas (clique para perguntar):")
    s1, s2, s3, s4 = st.columns(4)
    quick_question: str | None = None
    if s1.button("💰 Receita, pedidos e ticket médio", use_container_width=True):
        quick_question = "Qual foi a receita total, o número de pedidos concluídos e o ticket médio da loja?"
    if s2.button("🏙️ Top 5 cidades que mais vendem", use_container_width=True):
        quick_question = "Quais são as 5 cidades que mais vendem em receita concluída?"
    if s3.button("👤 Receita média por cliente", use_container_width=True):
        quick_question = "Qual é a receita média por cliente único nos pedidos concluídos?"
    if s4.button("📅 Eletrônicos no 1º trimestre", use_container_width=True):
        quick_question = "Analise o desempenho da categoria Eletrônicos entre 2025-01-01 e 2025-03-31."

    typed_question = st.chat_input(
        "Digite sua pergunta sobre vendas (ex.: Qual a taxa de cancelamento de Livros?)..."
    )
    active_question = quick_question or typed_question

    if active_question:
        with st.spinner("Consultando ferramentas Python e gerando explicação..."):
            _process_chat_question(
                question=active_question,
                df=df,
                use_demo_mode=use_demo_mode,
                api_key=api_key,
                model_name=model_name,
            )

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("tools"):
                st.caption(f"Modelo / Motor: `{msg.get('model', '')}`")
                _render_tool_audit(msg["tools"])


def main() -> None:
    df = get_sales_dataframe()

    with st.sidebar:
        st.markdown("## 🧭 Data Pilot")
        st.caption("Painel Analítico & Agente de Vendas")
        menu = st.radio(
            "Navegação",
            options=["📊 Painel de Vendas", "💬 Conversa com os Dados"],
            index=0,
        )
        st.divider()

        st.markdown("### 🤖 Configuração do Chat IA")
        env_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        env_has_valid_key = is_api_key_configured(env_key)

        sidebar_key = st.text_input(
            "OpenRouter API Key",
            value="" if not env_has_valid_key else env_key,
            type="password",
            placeholder="sk-or-v1-...",
            help="Lida automaticamente do arquivo .env se configurado.",
        )
        effective_key = sidebar_key.strip() or (env_key if env_has_valid_key else "")
        key_ready = is_api_key_configured(effective_key)

        model_name = st.text_input(
            "Modelo OpenRouter",
            value=os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL),
            help="Use 'openrouter/free' ou outro modelo com suporte a Tool Calling.",
        )

        use_demo_mode = st.toggle(
            "Modo Demonstração Local",
            value=not key_ready,
            help=(
                "Executa as mesmas ferramentas Python via roteador determinístico local quando "
                "OPENROUTER_API_KEY ainda não foi definida ou quando o modelo gratuito atingir limite."
            ),
        )

        if key_ready and not use_demo_mode:
            st.success(f"Conectado ao OpenRouter (`{model_name}`)")
        else:
            st.info("Roteador Determinístico Local ativo (100% compatível com as ferramentas Python).")

        if st.button("🗑️ Limpar Conversa", use_container_width=True):
            st.session_state.pop("chat_messages", None)
            st.rerun()

        st.divider()
        total_rec = format_brl(float(df[df["status"] == "concluido"]["receita"].sum()))
        st.caption(
            f"**Base carregada:** `{len(df):,}` pedidos únicos (`2025`)\n\n"
            f"**Receita concluída global:** `{total_rec}`"
        )

    if menu == "📊 Painel de Vendas":
        render_dashboard_page(df)
    else:
        render_chat_page(
            df=df,
            use_demo_mode=use_demo_mode,
            api_key=effective_key,
            model_name=model_name,
        )


if __name__ == "__main__":
    main()
