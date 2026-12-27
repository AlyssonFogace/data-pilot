"""Catálogo de ferramentas (Tool Calling JSON Schema) e despachante determinístico.

Cada ferramenta mapeia 1:1 para uma função testada de ``src.metrics``.
As descrições foram engenheiradas para desambiguar intenções próximas (ex.: *ticket médio por pedido*
versus *receita média por cliente*, ou *consulta global* versus *recorte por período de datas*).
"""

from __future__ import annotations

import logging
from typing import Any, Callable

import pandas as pd

from src.metrics import (
    analisar_desempenho_periodo,
    calcular_receita_media_por_cliente,
    calcular_receita_mensal,
    calcular_receita_total,
    calcular_taxa_cancelamento,
    calcular_ticket_medio,
    comparar_receita_por_categoria,
    contar_clientes_unicos,
    contar_pedidos_concluidos,
    listar_top_cidades_vendas,
)

logger = logging.getLogger(__name__)

VALID_CATEGORIES = [
    "Eletrônicos",
    "Informática",
    "Casa e Decoração",
    "Livros",
    "Esporte e Lazer",
]

CATEGORY_PROP: dict[str, Any] = {
    "type": "string",
    "description": (
        "Filtro opcional de categoria de produto. Valores válidos: "
        "'Eletrônicos', 'Informática', 'Casa e Decoração', 'Livros', 'Esporte e Lazer'. "
        "Omita quando a pergunta for sobre toda a loja."
    ),
}

DATE_START_PROP: dict[str, Any] = {
    "type": "string",
    "description": "Data inicial opcional no formato ISO YYYY-MM-DD (ex.: '2025-01-01').",
}

DATE_END_PROP: dict[str, Any] = {
    "type": "string",
    "description": "Data final opcional no formato ISO YYYY-MM-DD (ex.: '2025-03-31').",
}

OPTIONAL_SCOPE_PARAMS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "categoria": CATEGORY_PROP,
        "data_inicio": DATE_START_PROP,
        "data_fim": DATE_END_PROP,
    },
    "additionalProperties": False,
}

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calcular_receita_total",
            "description": (
                "Calcula o faturamento / receita total em reais (R$) somando exclusivamente pedidos "
                "concluídos. Use para perguntas sobre quanto a loja vendeu ou faturou no total ou em uma categoria."
            ),
            "parameters": OPTIONAL_SCOPE_PARAMS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "contar_pedidos_concluidos",
            "description": (
                "Conta quantos pedidos foram concluídos com sucesso e o total de unidades vendidas. "
                "Use para perguntas sobre volume/quantidade de pedidos ou vendas fechadas."
            ),
            "parameters": OPTIONAL_SCOPE_PARAMS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calcular_ticket_medio",
            "description": (
                "Calcula o ticket médio por pedido concluído (receita dividida pela quantidade de pedidos). "
                "Não confunda com receita média por cliente: use esta ferramenta quando a pergunta pedir 'ticket médio' ou 'valor médio por pedido'."
            ),
            "parameters": OPTIONAL_SCOPE_PARAMS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "contar_clientes_unicos",
            "description": (
                "Conta quantos clientes distintos compraram pedidos concluídos. "
                "Use para perguntas sobre número de clientes únicos ou base ativa de compradores."
            ),
            "parameters": OPTIONAL_SCOPE_PARAMS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calcular_taxa_cancelamento",
            "description": (
                "Calcula a taxa percentual de cancelamento (%) e a contagem de pedidos cancelados, "
                "concluídos e pendentes sobre o total de pedidos."
            ),
            "parameters": OPTIONAL_SCOPE_PARAMS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calcular_receita_media_por_cliente",
            "description": (
                "Calcula a receita média por cliente único (ARPU = receita concluída dividida por clientes únicos) "
                "e a média de pedidos por cliente. Use quando perguntarem quanto cada cliente gasta em média no acumulado."
            ),
            "parameters": OPTIONAL_SCOPE_PARAMS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calcular_receita_mensal",
            "description": (
                "Retorna a evolução da receita e pedidos concluídos mês a mês (YYYY-MM) e identifica o melhor mês de vendas. "
                "Use para perguntas sobre faturamento mensal, sazonalidade, melhor mês ou evolução ao longo do ano."
            ),
            "parameters": OPTIONAL_SCOPE_PARAMS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "listar_top_cidades_vendas",
            "description": (
                "Lista o ranking das cidades que mais vendem em receita concluída (padrão: Top 5 cidades). "
                "Use para perguntas sobre melhores cidades, regiões líderes ou onde a loja mais vende."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "top_n": {
                        "type": "integer",
                        "description": "Quantidade de cidades no ranking (padrão 5, máximo 20).",
                    },
                    "categoria": CATEGORY_PROP,
                    "data_inicio": DATE_START_PROP,
                    "data_fim": DATE_END_PROP,
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analisar_desempenho_periodo",
            "description": (
                "Consolida um relatório executivo completo (receita, pedidos, ticket médio, clientes únicos, "
                "receita média por cliente, taxa de cancelamento e top cidades) entre uma data inicial e uma data final obrigatórias. "
                "Use sempre que o usuário pedir um resumo, balanço ou desempenho de um período específico (ex.: 1º trimestre, um mês ou intervalo entre duas datas)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "data_inicio": {
                        "type": "string",
                        "description": "Data inicial obrigatória no formato YYYY-MM-DD (ex.: '2025-01-01').",
                    },
                    "data_fim": {
                        "type": "string",
                        "description": "Data final obrigatória no formato YYYY-MM-DD (ex.: '2025-03-31').",
                    },
                    "categoria": CATEGORY_PROP,
                },
                "required": ["data_inicio", "data_fim"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "comparar_receita_por_categoria",
            "description": (
                "Compara todas as categorias de produtos ordenadas por receita concluída, exibindo participação %, "
                "pedidos e ticket médio de cada categoria. Use quando perguntarem qual categoria mais vendeu ou pedirem ranking de categorias."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "data_inicio": DATE_START_PROP,
                    "data_fim": DATE_END_PROP,
                },
                "additionalProperties": False,
            },
        },
    },
]

TOOL_DISPATCH_TABLE: dict[str, Callable[..., dict[str, Any]]] = {
    "calcular_receita_total": calcular_receita_total,
    "contar_pedidos_concluidos": contar_pedidos_concluidos,
    "calcular_ticket_medio": calcular_ticket_medio,
    "contar_clientes_unicos": contar_clientes_unicos,
    "calcular_taxa_cancelamento": calcular_taxa_cancelamento,
    "calcular_receita_media_por_cliente": calcular_receita_media_por_cliente,
    "calcular_receita_mensal": calcular_receita_mensal,
    "listar_top_cidades_vendas": listar_top_cidades_vendas,
    "analisar_desempenho_periodo": analisar_desempenho_periodo,
    "comparar_receita_por_categoria": comparar_receita_por_categoria,
}


def execute_tool(tool_name: str, arguments: dict[str, Any] | None, df: pd.DataFrame) -> dict[str, Any]:
    """Executa uma ferramenta registrada de forma segura e retorna um dicionário serializável em JSON."""
    if tool_name not in TOOL_DISPATCH_TABLE:
        return {
            "erro": f"Ferramenta '{tool_name}' não existe. Ferramentas válidas: {sorted(TOOL_DISPATCH_TABLE)}"
        }

    safe_args = {k: v for k, v in (arguments or {}).items() if v not in (None, "")}
    func = TOOL_DISPATCH_TABLE[tool_name]
    try:
        result = func(df, **safe_args)
        logger.info("Ferramenta executada: %s(%s)", tool_name, safe_args)
        return result
    except Exception as exc:  # noqa: BLE001
        logger.warning("Erro ao executar ferramenta %s(%s): %s", tool_name, safe_args, exc)
        return {"erro": f"Falha na execução de '{tool_name}': {exc}"}
