"""Camada de Orquestração do Agente Conversacional via OpenRouter (sem frameworks externos).

Fluxo de execução (Function / Tool Calling puro via API REST OpenRouter):
1. Envia a pergunta do usuário junto da lista declarativa ``TOOLS_SCHEMA``;
2. O modelo analisa a intenção e solicita a chamada de uma ou mais funções Python pelo nome;
3. O Python executa determinísticamente cada função sobre o ``DataFrame`` limpo;
4. Os resultados exatos retornam ao modelo como mensagens ``role='tool'``;
5. O modelo redige a explicação em português usando exclusivamente os números calculados pelo Python.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

from src.data_pipeline import CANONICAL_CATEGORIES, strip_accents_lower
from src.tools import TOOLS_SCHEMA, execute_tool

load_dotenv()
logger = logging.getLogger(__name__)

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENROUTER_MODEL = "openrouter/free"

SYSTEM_PROMPT = """Você é o Data Pilot, um assistente analítico de vendas preciso e objetivo.

REGRAS OBRIGATÓRIAS:
1. NUNCA invente, estime ou calcule números de cabeça. Para qualquer pergunta sobre dados, métricas, vendas, clientes, cidades, categorias, meses ou cancelamentos, chame obrigatoriamente uma ou mais ferramentas disponíveis.
2. Responda sempre em português do Brasil claro, executivo e direto.
3. Reproduza fielmente os valores monetários em reais (R$) e percentuais (%) retornados pelas ferramentas Python.
4. Informe explicitamente na resposta qual recorte foi considerado (ex.: pedidos concluídos, categoria filtrada ou período analisado).
5. A base de vendas cobre o ano de 2025 (2025-01-01 a 2025-12-31). Quando o usuário citar trimestres ou meses sem informar o ano (ex.: 'primeiro trimestre' ou 'novembro'), assuma o ano de 2025."""


@dataclass
class ToolAuditRecord:
    """Registro auditável de cada ferramenta Python acionada para responder à pergunta."""

    tool_name: str
    arguments: dict[str, Any]
    output: dict[str, Any]


@dataclass
class AgentResponse:
    """Resposta consolidada do agente contendo texto explicativo e trilha de auditoria."""

    answer: str
    model_used: str
    tool_calls: list[ToolAuditRecord] = field(default_factory=list)
    error: str | None = None


def is_api_key_configured(explicit_key: str | None = None) -> bool:
    """Verifica se há uma chave válida do OpenRouter configurada (não vazia e diferente do placeholder)."""
    key = (explicit_key or os.getenv("OPENROUTER_API_KEY", "")).strip()
    placeholders = {"", "cole_sua_chave_openrouter_aqui", "sua_chave_aqui", "your_api_key_here"}
    return key not in placeholders


def _post_openrouter(
    api_key: str,
    payload: dict[str, Any],
    timeout: int = 45,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Envia requisição HTTP ao OpenRouter com retentativa exponencial para limites do tier gratuito."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "https://github.com/AlyssonFogace/agente"),
        "X-Title": os.getenv("OPENROUTER_APP_NAME", "Data Pilot"),
    }

    last_error = "Falha desconhecida ao contatar OpenRouter."
    for attempt in range(max_retries + 1):
        try:
            response = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=timeout)
            if response.status_code == 200:
                data = response.json()
                if "error" in data:
                    last_error = f"Erro retornado pelo provedor OpenRouter: {data['error']}"
                else:
                    return data
            elif response.status_code in (429, 502, 503, 504):
                last_error = (
                    f"Limite temporário ou instabilidade no modelo gratuito (HTTP {response.status_code})."
                )
            else:
                try:
                    detail = response.json().get("error", {}).get("message", response.text[:250])
                except ValueError:
                    detail = response.text[:250]
                raise RuntimeError(f"Erro OpenRouter (HTTP {response.status_code}): {detail}")
        except requests.RequestException as exc:
            last_error = f"Erro de rede ao acessar OpenRouter: {exc}"

        if attempt < max_retries:
            time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(last_error)


def ask_openrouter_agent(
    user_question: str,
    df: pd.DataFrame,
    chat_history: list[dict[str, str]] | None = None,
    api_key: str | None = None,
    model: str | None = None,
    max_tool_rounds: int = 4,
) -> AgentResponse:
    """Executa o ciclo completo de Tool Calling no OpenRouter e retorna a resposta auditada."""
    resolved_key = (api_key or os.getenv("OPENROUTER_API_KEY", "")).strip()
    resolved_model = (model or os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)).strip()

    if not is_api_key_configured(resolved_key):
        return AgentResponse(
            answer=(
                "⚠️ Chave `OPENROUTER_API_KEY` não configurada. Defina sua chave no arquivo `.env` "
                "(ou cole na barra lateral) ou ative o **Modo Demonstração Local** para testar as ferramentas."
            ),
            model_used="nenhum",
            error="missing_api_key",
        )

    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in (chat_history or [])[-6:]:
        if msg.get("role") in ("user", "assistant") and msg.get("content"):
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_question})

    audit_records: list[ToolAuditRecord] = []
    actual_model = resolved_model

    try:
        for _ in range(max_tool_rounds):
            payload = {
                "model": resolved_model,
                "messages": messages,
                "tools": TOOLS_SCHEMA,
                "tool_choice": "auto",
                "temperature": 0.1,
            }
            data = _post_openrouter(resolved_key, payload)
            actual_model = data.get("model", resolved_model)

            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError("OpenRouter retornou uma resposta sem 'choices'.")

            assistant_msg = choices[0].get("message", {})
            tool_calls = assistant_msg.get("tool_calls") or []

            if not tool_calls:
                final_text = (assistant_msg.get("content") or "").strip()
                if not final_text:
                    final_text = "Não foi possível gerar uma explicação textual a partir do modelo selecionado."
                return AgentResponse(
                    answer=final_text,
                    model_used=actual_model,
                    tool_calls=audit_records,
                )

            messages.append({
                "role": "assistant",
                "content": assistant_msg.get("content") or "",
                "tool_calls": tool_calls,
            })

            for tc in tool_calls:
                fn_block = tc.get("function", {})
                fn_name = fn_block.get("name", "")
                raw_args = fn_block.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except json.JSONDecodeError:
                    parsed_args = {}

                if not isinstance(parsed_args, dict):
                    parsed_args = {}

                tool_output = execute_tool(fn_name, parsed_args, df)
                audit_records.append(
                    ToolAuditRecord(tool_name=fn_name, arguments=parsed_args, output=tool_output)
                )

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", fn_name),
                    "name": fn_name,
                    "content": json.dumps(tool_output, ensure_ascii=False),
                })

        # Caso o modelo atinja o limite de rodadas de ferramentas, pede síntese final sem novas tools
        final_data = _post_openrouter(
            resolved_key,
            {"model": resolved_model, "messages": messages, "temperature": 0.1},
        )
        final_answer = (
            final_data.get("choices", [{}])[0].get("message", {}).get("content") or ""
        ).strip()
        return AgentResponse(
            answer=final_answer or "Consulta concluída com base nas ferramentas executadas.",
            model_used=final_data.get("model", actual_model),
            tool_calls=audit_records,
        )

    except Exception as exc:  # noqa: BLE001
        logger.error("Erro na consulta ao OpenRouter: %s", exc)
        return AgentResponse(
            answer=(
                f"⚠️ Não foi possível concluir a chamada ao modelo `{resolved_model}` no OpenRouter: **{exc}**\n\n"
                "💡 *Dica:* Modelos gratuitos (`openrouter/free`) podem sofrer limite temporário ou rotear para "
                "um provedor sem suporte a *tool calling*. Tente enviar novamente em alguns segundos, troque o "
                "modelo na barra lateral ou utilize o **Modo Demonstração Local**."
            ),
            model_used=resolved_model,
            tool_calls=audit_records,
            error=str(exc),
        )


def _extract_category_from_text(norm_text: str) -> str | None:
    for key, label in CANONICAL_CATEGORIES.items():
        if key in norm_text:
            return label
    if "casa" in norm_text or "decoracao" in norm_text:
        return "Casa e Decoração"
    if "esporte" in norm_text or "lazer" in norm_text:
        return "Esporte e Lazer"
    return None


def _extract_date_range_from_text(raw_text: str, norm_text: str) -> tuple[str | None, str | None]:
    iso_dates = re.findall(r"\b(202\d-\d{2}-\d{2})\b", raw_text)
    if len(iso_dates) >= 2:
        return iso_dates[0], iso_dates[1]

    br_dates = re.findall(r"\b(\d{2})/(\d{2})/(202\d)\b", raw_text)
    if len(br_dates) >= 2:
        d1 = f"{br_dates[0][2]}-{br_dates[0][1]}-{br_dates[0][0]}"
        d2 = f"{br_dates[1][2]}-{br_dates[1][1]}-{br_dates[1][0]}"
        return d1, d2

    quarters = {
        "primeiro trimestre": ("2025-01-01", "2025-03-31"),
        "1 trimestre": ("2025-01-01", "2025-03-31"),
        "1o trimestre": ("2025-01-01", "2025-03-31"),
        "segundo trimestre": ("2025-04-01", "2025-06-30"),
        "2 trimestre": ("2025-04-01", "2025-06-30"),
        "terceiro trimestre": ("2025-07-01", "2025-09-30"),
        "3 trimestre": ("2025-07-01", "2025-09-30"),
        "quarto trimestre": ("2025-10-01", "2025-12-31"),
        "4 trimestre": ("2025-10-01", "2025-12-31"),
        "primeiro semestre": ("2025-01-01", "2025-06-30"),
        "1 semestre": ("2025-01-01", "2025-06-30"),
        "segundo semestre": ("2025-07-01", "2025-12-31"),
        "2 semestre": ("2025-07-01", "2025-12-31"),
    }
    for phrase, bounds in quarters.items():
        if phrase in norm_text:
            return bounds
    return None, None


def run_local_demo_router(user_question: str, df: pd.DataFrame) -> AgentResponse:
    """Roteador determinístico local para testes offline / CI sem chave de API externa.

    Aciona exatamente o mesmo despachante ``execute_tool`` utilizado pelo OpenRouter,
    permitindo validar todas as ferramentas mesmo sem conexão ou chave configurada.
    """
    norm = strip_accents_lower(user_question)
    cat = _extract_category_from_text(norm)
    d_start, d_end = _extract_date_range_from_text(user_question, norm)

    base_args: dict[str, Any] = {}
    if cat:
        base_args["categoria"] = cat
    if d_start and d_end:
        base_args["data_inicio"] = d_start
        base_args["data_fim"] = d_end

    scope_label = f" na categoria **{cat}**" if cat else " em **todas as categorias**"
    if d_start and d_end:
        scope_label += f" no período de **`{d_start}` a `{d_end}`**"

    if "cidade" in norm:
        match_n = re.search(r"\btop\s*(\d+)\b|\b(\d+)\s*cidades\b", norm)
        top_n = int(match_n.group(1) or match_n.group(2)) if match_n else 5
        args = {"top_n": top_n, **base_args}
        res = execute_tool("listar_top_cidades_vendas", args, df)
        linhas = [
            f"{item['posicao']}. **{item['cidade']}** — {item['receita_formatada']} "
            f"({item['pedidos_concluidos']} pedidos | {item['participacao_pct']}% da receita)"
            for item in res["ranking"]
        ]
        texto = f"As **Top {top_n} cidades em vendas concluídas**{scope_label} são:\n\n" + "\n".join(linhas)
        return AgentResponse(
            answer=texto,
            model_used="roteador-deterministico-local",
            tool_calls=[ToolAuditRecord("listar_top_cidades_vendas", args, res)],
        )

    if (d_start and d_end) and any(w in norm for w in ("resumo", "desempenho", "periodo", "balanco", "trimestre", "semestre", "entre")):
        args = {"data_inicio": d_start, "data_fim": d_end}
        if cat:
            args["categoria"] = cat
        res = execute_tool("analisar_desempenho_periodo", args, df)
        cidades_top = ", ".join(
            f"{c['cidade']} ({c['receita_formatada']})" for c in res["top_3_cidades_no_periodo"]
        )
        texto = (
            f"Resumo executivo de vendas{scope_label} (pedidos concluídos):\n\n"
            f"- **Receita Total:** {res['receita_formatada']}\n"
            f"- **Pedidos Concluídos:** {res['pedidos_concluidos']}\n"
            f"- **Ticket Médio:** {res['ticket_medio_formatado']}\n"
            f"- **Clientes Únicos:** {res['clientes_unicos']} "
            f"(Receita média por cliente: **{res['receita_media_por_cliente_formatada']}**)\n"
            f"- **Taxa de Cancelamento no Período:** {res['taxa_cancelamento_formatada']}\n"
            f"- **Líderes Regionais:** {cidades_top}"
        )
        return AgentResponse(
            answer=texto,
            model_used="roteador-deterministico-local",
            tool_calls=[ToolAuditRecord("analisar_desempenho_periodo", args, res)],
        )

    if "cancelamento" in norm or "cancelad" in norm:
        res = execute_tool("calcular_taxa_cancelamento", base_args, df)
        texto = (
            f"A **taxa de cancelamento**{scope_label} é de **{res['taxa_cancelamento_formatada']}** "
            f"(`{res['pedidos_cancelados']}` pedidos cancelados em um total de `{res['total_pedidos']}` pedidos, "
            f"com `{res['pedidos_concluidos']}` concluídos e `{res['pedidos_pendentes']}` pendentes)."
        )
        return AgentResponse(
            answer=texto,
            model_used="roteador-deterministico-local",
            tool_calls=[ToolAuditRecord("calcular_taxa_cancelamento", base_args, res)],
        )

    if ("receita media" in norm or "gasto medio" in norm or "media por cliente" in norm) and "cliente" in norm:
        res = execute_tool("calcular_receita_media_por_cliente", base_args, df)
        texto = (
            f"A **receita média por cliente único**{scope_label} (pedidos concluídos) é de "
            f"**{res['receita_media_formatada']}**, distribuída entre **{res['clientes_unicos']} clientes únicos** "
            f"(média de `{res['media_pedidos_por_cliente']}` pedidos concluídos por cliente)."
        )
        return AgentResponse(
            answer=texto,
            model_used="roteador-deterministico-local",
            tool_calls=[ToolAuditRecord("calcular_receita_media_por_cliente", base_args, res)],
        )

    if ("ticket" in norm or "valor medio por pedido" in norm) and "receita" not in norm:
        res = execute_tool("calcular_ticket_medio", base_args, df)
        texto = (
            f"O **ticket médio** dos pedidos concluídos{scope_label} é de "
            f"**{res['ticket_medio_formatado']}** (calculado sobre `{res['pedidos_concluidos']}` pedidos concluídos)."
        )
        return AgentResponse(
            answer=texto,
            model_used="roteador-deterministico-local",
            tool_calls=[ToolAuditRecord("calcular_ticket_medio", base_args, res)],
        )

    if "cliente" in norm:
        res = execute_tool("contar_clientes_unicos", base_args, df)
        texto = (
            f"Foram atendidos **{res['clientes_unicos']} clientes únicos** com pedidos concluídos{scope_label} "
            f"(totalizando `{res['pedidos_concluidos']}` pedidos concluídos)."
        )
        return AgentResponse(
            answer=texto,
            model_used="roteador-deterministico-local",
            tool_calls=[ToolAuditRecord("contar_clientes_unicos", base_args, res)],
        )

    if "mensal" in norm or "mes" in norm or "meses" in norm:
        res = execute_tool("calcular_receita_mensal", base_args, df)
        best = res["melhor_mes"]
        linhas = [
            f"- `{m['ano_mes']}`: **{m['receita_formatada']}** ({m['pedidos_concluidos']} pedidos)"
            for m in res["serie_mensal"]
        ]
        destaque = (
            f"O pico ocorreu em **`{best['ano_mes']}`** com **{best['receita_formatada']}**."
            if best
            else ""
        )
        texto = f"Evolução da **receita mensal concluída**{scope_label}:\n\n" + "\n".join(linhas) + f"\n\n{destaque}"
        return AgentResponse(
            answer=texto,
            model_used="roteador-deterministico-local",
            tool_calls=[ToolAuditRecord("calcular_receita_mensal", base_args, res)],
        )

    if "categoria" in norm and not cat:
        args = {k: v for k, v in base_args.items() if k != "categoria"}
        res = execute_tool("comparar_receita_por_categoria", args, df)
        linhas = [
            f"- **{c['categoria']}**: {c['receita_formatada']} ({c['participacao_pct']}% | "
            f"{c['pedidos_concluidos']} pedidos | Ticket médio: {c['ticket_medio_formatado']})"
            for c in res["categorias"]
        ]
        texto = "Comparativo de **receita concluída por categoria**:\n\n" + "\n".join(linhas)
        return AgentResponse(
            answer=texto,
            model_used="roteador-deterministico-local",
            tool_calls=[ToolAuditRecord("comparar_receita_por_categoria", args, res)],
        )

    if "quantos pedidos" in norm or "quantidade de pedidos" in norm or "total de pedidos" in norm:
        res = execute_tool("contar_pedidos_concluidos", base_args, df)
        texto = (
            f"O total de **pedidos concluídos**{scope_label} é de **`{res['pedidos_concluidos']}` pedidos** "
            f"(`{res['unidades_vendidas']}` unidades vendidas)."
        )
        return AgentResponse(
            answer=texto,
            model_used="roteador-deterministico-local",
            tool_calls=[ToolAuditRecord("contar_pedidos_concluidos", base_args, res)],
        )

    # Fallback padrão: visão executiva de receita + pedidos + ticket médio
    rec = execute_tool("calcular_receita_total", base_args, df)
    tkt = execute_tool("calcular_ticket_medio", base_args, df)
    texto = (
        f"Nos pedidos concluídos{scope_label}, a **receita total** é de **{rec['receita_formatada']}**, "
        f"com **`{rec['pedidos_concluidos']}` pedidos concluídos** e **ticket médio** de **{tkt['ticket_medio_formatado']}**."
    )
    return AgentResponse(
        answer=texto,
        model_used="roteador-deterministico-local",
        tool_calls=[
            ToolAuditRecord("calcular_receita_total", base_args, rec),
            ToolAuditRecord("calcular_ticket_medio", base_args, tkt),
        ],
    )
