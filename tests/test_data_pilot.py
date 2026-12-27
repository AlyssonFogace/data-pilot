"""Suíte automatizada de testes (Pytest) para todas as camadas do Data Pilot."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from scripts.generate_raw_sales import generate_raw_dataset
from src.agent import ask_openrouter_agent, run_local_demo_router
from src.data_pipeline import load_clean_sales, prepare_sales_data
from src.metrics import (
    analisar_desempenho_periodo,
    calcular_receita_media_por_cliente,
    calcular_receita_mensal,
    calcular_receita_total,
    calcular_taxa_cancelamento,
    calcular_ticket_medio,
    contar_clientes_unicos,
    contar_pedidos_concluidos,
    listar_top_cidades_vendas,
)
from src.tools import TOOLS_SCHEMA, execute_tool


@pytest.fixture()
def sample_clean_df(tmp_path: Path) -> pd.DataFrame:
    """Cria uma planilha bruta controlada com datas mistas, duplicatas e status variados."""
    raw_csv = tmp_path / "sales.csv"
    clean_csv = tmp_path / "sales_clean.csv"
    raw_csv.write_text(
        "id_pedido,data,cliente,cidade,categoria,produto,quantidade,preco_unitario,status\n"
        "PED-0001,2025-01-10,CLI-01, sao paulo ,Eletrônicos,Fone,2,100.50,Concluído\n"
        "PED-0001,2025-01-10,CLI-01, sao paulo ,Eletrônicos,Fone,2,100.50,Concluído\n"
        "PED-0002,15/02/2025,CLI-02,Curitiba,LIVROS,Python,1,99.00,finalizado\n"
        "PED-0003,2025/03/20,CLI-01,São Paulo,Eletrônicos,Mouse,3,50.00,CANCELADO\n"
        "PED-0004,2025-03-25,CLI-03,Recife,Livros,IA,1,120.00,Pendente\n",
        encoding="utf-8",
    )
    report = prepare_sales_data(raw_path=raw_csv, clean_path=clean_csv)
    assert report.raw_rows == 5
    assert report.clean_rows == 4
    assert report.duplicates_removed == 1

    # Garante conformidade estrita: separador ';' e vírgula decimal ','
    raw_clean_text = clean_csv.read_text(encoding="utf-8")
    assert ";" in raw_clean_text
    assert "201,0" in raw_clean_text or "100,5" in raw_clean_text

    return load_clean_sales(clean_path=clean_csv, raw_path=raw_csv)


def test_metrics_only_count_completed_orders_and_match_exact_math(sample_clean_df: pd.DataFrame) -> None:
    # Pedidos concluídos: PED-0001 (2 * 100.50 = 201.00) e PED-0002 (1 * 99.00 = 99.00) -> Total = 300.00
    rec = calcular_receita_total(sample_clean_df)
    ped = contar_pedidos_concluidos(sample_clean_df)
    tkt = calcular_ticket_medio(sample_clean_df)
    cli = contar_clientes_unicos(sample_clean_df)
    arpu = calcular_receita_media_por_cliente(sample_clean_df)
    canc = calcular_taxa_cancelamento(sample_clean_df)

    assert rec["receita_total"] == pytest.approx(300.00)
    assert ped["pedidos_concluidos"] == 2
    assert tkt["ticket_medio"] == pytest.approx(150.00)
    assert cli["clientes_unicos"] == 2
    assert arpu["receita_media_por_cliente"] == pytest.approx(150.00)
    # 1 cancelado entre 4 pedidos únicos = 25.00%
    assert canc["taxa_cancelamento_pct"] == pytest.approx(25.00)


def test_category_and_period_filtering_and_new_evolutions(sample_clean_df: pd.DataFrame) -> None:
    rec_elet = calcular_receita_total(sample_clean_df, categoria="eletronicos")
    assert rec_elet["receita_total"] == pytest.approx(201.00)

    periodo = analisar_desempenho_periodo(sample_clean_df, data_inicio="2025-02-01", data_fim="2025-02-28")
    assert periodo["receita_total"] == pytest.approx(99.00)
    assert periodo["pedidos_concluidos"] == 1

    top_cidades = listar_top_cidades_vendas(sample_clean_df, top_n=5)
    assert top_cidades["ranking"][0]["cidade"] == "São Paulo"
    assert top_cidades["ranking"][0]["receita"] == pytest.approx(201.00)

    mensal = calcular_receita_mensal(sample_clean_df)
    assert len(mensal["serie_mensal"]) == 2


def test_openrouter_agent_executes_requested_tool_and_never_invents_numbers(
    sample_clean_df: pd.DataFrame,
) -> None:
    first_api_response = MagicMock(status_code=200)
    first_api_response.json.return_value = {
        "model": "openrouter/free",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_01",
                            "type": "function",
                            "function": {
                                "name": "calcular_receita_total",
                                "arguments": json.dumps({"categoria": "Eletrônicos"}),
                            },
                        }
                    ],
                }
            }
        ],
    }

    second_api_response = MagicMock(status_code=200)
    second_api_response.json.return_value = {
        "model": "openrouter/free",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "A receita concluída da categoria Eletrônicos foi de R$ 201,00 em 1 pedido.",
                }
            }
        ],
    }

    with patch("src.agent.requests.post", side_effect=[first_api_response, second_api_response]) as mock_post:
        resp = ask_openrouter_agent(
            user_question="Qual a receita de Eletrônicos?",
            df=sample_clean_df,
            api_key="sk-or-v1-fake-test-key",
            model="openrouter/free",
        )

    assert mock_post.call_count == 2
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].tool_name == "calcular_receita_total"
    assert resp.tool_calls[0].output["receita_total"] == pytest.approx(201.00)
    assert "R$ 201,00" in resp.answer


def test_full_dataset_parity_between_dashboard_and_chat_tools(tmp_path: Path) -> None:
    raw_path = tmp_path / "sales.csv"
    clean_path = tmp_path / "sales_clean.csv"
    generate_raw_dataset(raw_path, n_unique_orders=200, seed=42)
    prepare_sales_data(raw_path=raw_path, clean_path=clean_path)
    df = load_clean_sales(clean_path=clean_path, raw_path=raw_path)

    assert len(TOOLS_SCHEMA) == 10
    dash_rec = calcular_receita_total(df)
    tool_rec = execute_tool("calcular_receita_total", {}, df)
    demo_resp = run_local_demo_router("Qual foi a receita total da loja?", df)

    assert dash_rec["receita_total"] == tool_rec["receita_total"]
    assert dash_rec["receita_formatada"] in demo_resp.answer
