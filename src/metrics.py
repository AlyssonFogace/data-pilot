"""Motor determinístico de métricas de negócio do Data Pilot.

Regra arquitetural central: **o Python calcula, a IA só explica**.
Tanto os cards/gráficos do painel Streamlit quanto as ferramentas chamadas pelo modelo
de linguagem invocam exatamente estas mesmas funções, garantindo paridade numérica de 100%.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.data_pipeline import CANONICAL_CATEGORIES, strip_accents_lower


def format_brl(value: float) -> str:
    """Formata um float no padrão monetário brasileiro (ex.: ``R$ 128.450,90``)."""
    formatted = f"{float(value):,.2f}"
    swapped = formatted.replace(",", "_").replace(".", ",").replace("_", ".")
    return f"R$ {swapped}"


def format_pct(value: float) -> str:
    """Formata um percentual com vírgula decimal (ex.: ``14,25%``)."""
    return f"{float(value):.2f}%".replace(".", ",")


def resolve_category_name(categoria: str | None) -> str | None:
    """Normaliza o nome da categoria informada pelo usuário ou modelo (tolerante a acentos/caixa)."""
    if not categoria:
        return None
    key = strip_accents_lower(categoria)
    if key in ("todas", "todas as categorias", "geral", "all", "none", "null"):
        return None
    if key in CANONICAL_CATEGORIES:
        return CANONICAL_CATEGORIES[key]
    for canon_key, canon_label in CANONICAL_CATEGORIES.items():
        if key in canon_key or canon_key in key:
            return canon_label
    return categoria.strip()


def apply_scope_filters(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> tuple[pd.DataFrame, dict[str, str | None]]:
    """Filtra o DataFrame por categoria e/ou intervalo de datas inclusivo (``YYYY-MM-DD``)."""
    scoped = df.copy()
    resolved_cat = resolve_category_name(categoria)

    if resolved_cat is not None:
        scoped = scoped[scoped["categoria"] == resolved_cat]

    start_str: str | None = None
    end_str: str | None = None

    if data_inicio:
        dt_start = pd.to_datetime(str(data_inicio).strip(), errors="coerce")
        if pd.isna(dt_start):
            raise ValueError(f"Data inicial inválida '{data_inicio}'. Utilize o formato YYYY-MM-DD.")
        scoped = scoped[scoped["data"] >= dt_start]
        start_str = dt_start.strftime("%Y-%m-%d")

    if data_fim:
        dt_end = pd.to_datetime(str(data_fim).strip(), errors="coerce")
        if pd.isna(dt_end):
            raise ValueError(f"Data final inválida '{data_fim}'. Utilize o formato YYYY-MM-DD.")
        scoped = scoped[scoped["data"] <= dt_end]
        end_str = dt_end.strftime("%Y-%m-%d")

    applied = {
        "categoria": resolved_cat or "Todas",
        "data_inicio": start_str,
        "data_fim": end_str,
    }
    return scoped, applied


def _filter_completed(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> tuple[pd.DataFrame, dict[str, str | None]]:
    scoped, applied = apply_scope_filters(df, categoria=categoria, data_inicio=data_inicio, data_fim=data_fim)
    completed = scoped[scoped["status"] == "concluido"]
    return completed, applied


def calcular_receita_total(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> dict[str, Any]:
    """Calcula a receita total considerando exclusivamente pedidos concluídos."""
    completed, filtros = _filter_completed(df, categoria, data_inicio, data_fim)
    receita = round(float(completed["receita"].sum()), 2) if not completed.empty else 0.0
    return {
        "metrica": "receita_total",
        "filtros": filtros,
        "receita_total": receita,
        "receita_formatada": format_brl(receita),
        "pedidos_concluidos": int(len(completed)),
    }


def contar_pedidos_concluidos(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> dict[str, Any]:
    """Conta a quantidade total de pedidos com status concluído."""
    completed, filtros = _filter_completed(df, categoria, data_inicio, data_fim)
    qtd_pedidos = int(len(completed))
    itens_vendidos = int(completed["quantidade"].sum()) if not completed.empty else 0
    return {
        "metrica": "pedidos_concluidos",
        "filtros": filtros,
        "pedidos_concluidos": qtd_pedidos,
        "unidades_vendidas": itens_vendidos,
    }


def calcular_ticket_medio(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> dict[str, Any]:
    """Calcula o ticket médio por pedido concluído (receita_total / pedidos_concluidos)."""
    completed, filtros = _filter_completed(df, categoria, data_inicio, data_fim)
    qtd = len(completed)
    receita = float(completed["receita"].sum()) if qtd > 0 else 0.0
    ticket = round(receita / qtd, 2) if qtd > 0 else 0.0
    return {
        "metrica": "ticket_medio",
        "filtros": filtros,
        "ticket_medio": ticket,
        "ticket_medio_formatado": format_brl(ticket),
        "pedidos_concluidos": int(qtd),
    }


def contar_clientes_unicos(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> dict[str, Any]:
    """Conta quantos clientes distintos realizaram pedidos concluídos."""
    completed, filtros = _filter_completed(df, categoria, data_inicio, data_fim)
    clientes = int(completed["cliente"].nunique()) if not completed.empty else 0
    return {
        "metrica": "clientes_unicos",
        "filtros": filtros,
        "clientes_unicos": clientes,
        "pedidos_concluidos": int(len(completed)),
    }


def calcular_taxa_cancelamento(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> dict[str, Any]:
    """Calcula a taxa percentual de cancelamento sobre o total de pedidos no escopo."""
    scoped, filtros = apply_scope_filters(df, categoria, data_inicio, data_fim)
    total = int(len(scoped))
    cancelados = int((scoped["status"] == "cancelado").sum())
    concluidos = int((scoped["status"] == "concluido").sum())
    pendentes = int((scoped["status"] == "pendente").sum())
    taxa = round((cancelados / total) * 100.0, 2) if total > 0 else 0.0
    return {
        "metrica": "taxa_cancelamento",
        "filtros": filtros,
        "taxa_cancelamento_pct": taxa,
        "taxa_cancelamento_formatada": format_pct(taxa),
        "pedidos_cancelados": cancelados,
        "pedidos_concluidos": concluidos,
        "pedidos_pendentes": pendentes,
        "total_pedidos": total,
    }


def calcular_receita_media_por_cliente(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> dict[str, Any]:
    """[Evolução 1 - Nova Métrica] Calcula a receita média gerada por cliente único (ARPU)."""
    completed, filtros = _filter_completed(df, categoria, data_inicio, data_fim)
    clientes = int(completed["cliente"].nunique()) if not completed.empty else 0
    receita = float(completed["receita"].sum()) if clientes > 0 else 0.0
    arpu = round(receita / clientes, 2) if clientes > 0 else 0.0
    pedidos_por_cliente = round(len(completed) / clientes, 2) if clientes > 0 else 0.0
    return {
        "metrica": "receita_media_por_cliente",
        "filtros": filtros,
        "receita_media_por_cliente": arpu,
        "receita_media_formatada": format_brl(arpu),
        "clientes_unicos": clientes,
        "media_pedidos_por_cliente": pedidos_por_cliente,
    }


def calcular_receita_mensal(
    df: pd.DataFrame,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> dict[str, Any]:
    """Agrega a receita e o volume de pedidos concluídos mês a mês (``YYYY-MM``)."""
    completed, filtros = _filter_completed(df, categoria, data_inicio, data_fim)
    if completed.empty:
        return {"metrica": "receita_mensal", "filtros": filtros, "serie_mensal": [], "melhor_mes": None}

    grouped = (
        completed.groupby("ano_mes", as_index=False)
        .agg(receita=("receita", "sum"), pedidos=("id_pedido", "count"))
        .sort_values("ano_mes")
    )
    grouped["receita"] = grouped["receita"].round(2)

    serie = [
        {
            "ano_mes": str(row["ano_mes"]),
            "receita": float(row["receita"]),
            "receita_formatada": format_brl(float(row["receita"])),
            "pedidos_concluidos": int(row["pedidos"]),
        }
        for _, row in grouped.iterrows()
    ]
    best_row = max(serie, key=lambda item: item["receita"])
    return {
        "metrica": "receita_mensal",
        "filtros": filtros,
        "melhor_mes": best_row,
        "serie_mensal": serie,
    }


def listar_top_cidades_vendas(
    df: pd.DataFrame,
    top_n: int = 5,
    categoria: str | None = None,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> dict[str, Any]:
    """[Evolução 2 - Novo Gráfico e Ranking] Lista as N cidades com maior receita concluída."""
    n_limit = max(1, min(int(top_n), 20))
    completed, filtros = _filter_completed(df, categoria, data_inicio, data_fim)
    if completed.empty:
        return {"metrica": "top_cidades_vendas", "filtros": filtros, "top_n": n_limit, "ranking": []}

    total_receita = float(completed["receita"].sum())
    grouped = (
        completed.groupby("cidade", as_index=False)
        .agg(receita=("receita", "sum"), pedidos=("id_pedido", "count"), clientes=("cliente", "nunique"))
        .sort_values(by=["receita", "pedidos"], ascending=False)
        .head(n_limit)
    )

    ranking = []
    for pos, (_, row) in enumerate(grouped.iterrows(), start=1):
        rec = round(float(row["receita"]), 2)
        share = round((rec / total_receita) * 100.0, 2) if total_receita > 0 else 0.0
        ranking.append({
            "posicao": pos,
            "cidade": str(row["cidade"]),
            "receita": rec,
            "receita_formatada": format_brl(rec),
            "participacao_pct": share,
            "pedidos_concluidos": int(row["pedidos"]),
            "clientes_unicos": int(row["clientes"]),
        })

    return {
        "metrica": "top_cidades_vendas",
        "filtros": filtros,
        "top_n": n_limit,
        "ranking": ranking,
    }


def analisar_desempenho_periodo(
    df: pd.DataFrame,
    data_inicio: str,
    data_fim: str,
    categoria: str | None = None,
) -> dict[str, Any]:
    """[Evolução 3 - Nova Intenção Parametrizada] Consolida todas as métricas em um intervalo de datas."""
    rec = calcular_receita_total(df, categoria=categoria, data_inicio=data_inicio, data_fim=data_fim)
    tkt = calcular_ticket_medio(df, categoria=categoria, data_inicio=data_inicio, data_fim=data_fim)
    arpu = calcular_receita_media_por_cliente(
        df, categoria=categoria, data_inicio=data_inicio, data_fim=data_fim
    )
    canc = calcular_taxa_cancelamento(df, categoria=categoria, data_inicio=data_inicio, data_fim=data_fim)
    top_city = listar_top_cidades_vendas(
        df, top_n=3, categoria=categoria, data_inicio=data_inicio, data_fim=data_fim
    )

    return {
        "metrica": "desempenho_periodo",
        "filtros": rec["filtros"],
        "receita_total": rec["receita_total"],
        "receita_formatada": rec["receita_formatada"],
        "pedidos_concluidos": rec["pedidos_concluidos"],
        "ticket_medio": tkt["ticket_medio"],
        "ticket_medio_formatado": tkt["ticket_medio_formatado"],
        "clientes_unicos": arpu["clientes_unicos"],
        "receita_media_por_cliente": arpu["receita_media_por_cliente"],
        "receita_media_por_cliente_formatada": arpu["receita_media_formatada"],
        "taxa_cancelamento_pct": canc["taxa_cancelamento_pct"],
        "taxa_cancelamento_formatada": canc["taxa_cancelamento_formatada"],
        "top_3_cidades_no_periodo": top_city["ranking"],
    }


def comparar_receita_por_categoria(
    df: pd.DataFrame,
    data_inicio: str | None = None,
    data_fim: str | None = None,
) -> dict[str, Any]:
    """Compara receita, pedidos concluídos e ticket médio entre todas as categorias de produtos."""
    completed, filtros = _filter_completed(df, categoria=None, data_inicio=data_inicio, data_fim=data_fim)
    if completed.empty:
        return {"metrica": "comparativo_categorias", "filtros": filtros, "categorias": []}

    total_rec = float(completed["receita"].sum())
    grouped = (
        completed.groupby("categoria", as_index=False)
        .agg(receita=("receita", "sum"), pedidos=("id_pedido", "count"), clientes=("cliente", "nunique"))
        .sort_values("receita", ascending=False)
    )

    items = []
    for _, row in grouped.iterrows():
        rec = round(float(row["receita"]), 2)
        ped = int(row["pedidos"])
        tkt = round(rec / ped, 2) if ped > 0 else 0.0
        share = round((rec / total_rec) * 100.0, 2) if total_rec > 0 else 0.0
        items.append({
            "categoria": str(row["categoria"]),
            "receita": rec,
            "receita_formatada": format_brl(rec),
            "participacao_pct": share,
            "pedidos_concluidos": ped,
            "ticket_medio": tkt,
            "ticket_medio_formatado": format_brl(tkt),
            "clientes_unicos": int(row["clientes"]),
        })
    return {
        "metrica": "comparativo_categorias",
        "filtros": filtros,
        "categorias": items,
    }
