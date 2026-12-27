"""Camada de Engenharia e Preparação de Dados (ETL) do Data Pilot.

Responsabilidades:
1. Ler a planilha bruta ``data/raw/sales.csv`` com Pandas;
2. Converter datas em múltiplos formatos (ISO ``YYYY-MM-DD``, brasileiro ``DD/MM/YYYY``, ``YYYY/MM/DD``);
3. Padronizar status transacionais (``concluido``, ``cancelado``, ``pendente``), cidades e categorias;
4. Remover registros duplicados (exatos e por ``id_pedido``);
5. Calcular determinísticamente a coluna ``receita = quantidade * preco_unitario``;
6. Persistir e recarregar ``data/processed/sales_clean.csv`` utilizando ``;`` como separador
   e ``,`` como separador decimal (padrão brasileiro exigido pela especificação).
"""

from __future__ import annotations

import logging
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "sales.csv"
DEFAULT_CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "sales_clean.csv"

STATUS_CANONICAL_MAP: dict[str, str] = {
    "concluido": "concluido",
    "finalizado": "concluido",
    "entregue": "concluido",
    "aprovado": "concluido",
    "pago": "concluido",
    "cancelado": "cancelado",
    "estornado": "cancelado",
    "devolvido": "cancelado",
    "pendente": "pendente",
    "em processamento": "pendente",
    "aguardando pagamento": "pendente",
}

CANONICAL_CATEGORIES: dict[str, str] = {
    "eletronicos": "Eletrônicos",
    "informatica": "Informática",
    "casa e decoracao": "Casa e Decoração",
    "livros": "Livros",
    "esporte e lazer": "Esporte e Lazer",
}

CANONICAL_CITIES: dict[str, str] = {
    "sao paulo": "São Paulo",
    "belo horizonte": "Belo Horizonte",
    "curitiba": "Curitiba",
    "porto alegre": "Porto Alegre",
    "recife": "Recife",
    "brasilia": "Brasília",
    "salvador": "Salvador",
    "florianopolis": "Florianópolis",
    "goiania": "Goiânia",
    "fortaleza": "Fortaleza",
}


@dataclass(frozen=True)
class DataQualityReport:
    """Relatório auditável das transformações executadas no pipeline de limpeza."""

    raw_rows: int
    clean_rows: int
    duplicates_removed: int
    invalid_rows_removed: int
    output_path: Path


def strip_accents_lower(value: str) -> str:
    """Remove acentos, espaços excedentes e converte texto para minúsculas."""
    normalized = unicodedata.normalize("NFKD", str(value).strip())
    ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return " ".join(ascii_text.lower().split())


def _parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Converte série textual com múltiplos formatos de data sem ambiguidade dia/mês."""
    cleaned = series.astype(str).str.strip()
    parsed = pd.to_datetime(cleaned, format="%Y-%m-%d", errors="coerce")

    mask_br = parsed.isna()
    if mask_br.any():
        parsed.loc[mask_br] = pd.to_datetime(cleaned.loc[mask_br], format="%d/%m/%Y", errors="coerce")

    mask_slash_iso = parsed.isna()
    if mask_slash_iso.any():
        parsed.loc[mask_slash_iso] = pd.to_datetime(
            cleaned.loc[mask_slash_iso], format="%Y/%m/%d", errors="coerce"
        )

    mask_fallback = parsed.isna()
    if mask_fallback.any():
        parsed.loc[mask_fallback] = pd.to_datetime(
            cleaned.loc[mask_fallback], dayfirst=True, errors="coerce"
        )
    return parsed


def _normalize_label(raw_value: str, canonical_lookup: dict[str, str]) -> str:
    key = strip_accents_lower(raw_value)
    if key in canonical_lookup:
        return canonical_lookup[key]
    return " ".join(str(raw_value).strip().split()).title()


def clean_sales_dataframe(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Aplica todas as regras de negócio de saneamento sobre o DataFrame bruto."""
    required_cols = {
        "id_pedido",
        "data",
        "cliente",
        "cidade",
        "categoria",
        "produto",
        "quantidade",
        "preco_unitario",
        "status",
    }
    missing = required_cols - set(df_raw.columns)
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes em sales.csv: {sorted(missing)}")

    df = df_raw.copy()
    initial_count = len(df)

    df["id_pedido"] = df["id_pedido"].astype(str).str.strip().str.upper()
    df["cliente"] = df["cliente"].astype(str).str.strip().str.upper()
    df["produto"] = df["produto"].astype(str).str.strip()
    df["cidade"] = df["cidade"].apply(lambda v: _normalize_label(v, CANONICAL_CITIES))
    df["categoria"] = df["categoria"].apply(lambda v: _normalize_label(v, CANONICAL_CATEGORIES))

    # Padronização de status
    df["status_key"] = df["status"].apply(strip_accents_lower)
    df["status"] = df["status_key"].map(STATUS_CANONICAL_MAP)
    df = df.drop(columns=["status_key"])

    # Conversão de datas e valores numéricos
    df["data"] = _parse_mixed_dates(df["data"])
    df["quantidade"] = pd.to_numeric(df["quantidade"], errors="coerce")
    if df["preco_unitario"].dtype == object:
        price_str = df["preco_unitario"].astype(str).str.strip().str.replace(",", ".", regex=False)
        df["preco_unitario"] = pd.to_numeric(price_str, errors="coerce")
    else:
        df["preco_unitario"] = pd.to_numeric(df["preco_unitario"], errors="coerce")

    # Remoção de duplicados (mantém primeira ocorrência válida por id_pedido)
    before_dedup = len(df)
    df = df.drop_duplicates().drop_duplicates(subset=["id_pedido"], keep="first")
    duplicates_removed = before_dedup - len(df)

    # Filtro de integridade: remove linhas sem data, sem status mapeado ou com valores inválidos
    valid_mask = (
        df["data"].notna()
        & df["status"].notna()
        & df["quantidade"].notna()
        & (df["quantidade"] > 0)
        & df["preco_unitario"].notna()
        & (df["preco_unitario"] >= 0)
    )
    invalid_removed = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()

    df["quantidade"] = df["quantidade"].astype(int)
    df["preco_unitario"] = df["preco_unitario"].round(2)
    df["receita"] = (df["quantidade"] * df["preco_unitario"]).round(2)
    df["ano_mes"] = df["data"].dt.strftime("%Y-%m")

    df = df.sort_values(by=["data", "id_pedido"]).reset_index(drop=True)
    logger.info(
        "ETL concluído: %d linhas brutas -> %d linhas limpas (%d duplicadas, %d inválidas).",
        initial_count,
        len(df),
        duplicates_removed,
        invalid_removed,
    )
    return df, duplicates_removed, invalid_removed


def prepare_sales_data(
    raw_path: Path = DEFAULT_RAW_PATH,
    clean_path: Path = DEFAULT_CLEAN_PATH,
) -> DataQualityReport:
    """Executa o pipeline ETL completo e salva o CSV limpo com ``sep=';'`` e ``decimal=','``."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Arquivo bruto não encontrado: {raw_path}")

    df_raw = pd.read_csv(raw_path, encoding="utf-8")
    df_clean, dups_removed, invalid_removed = clean_sales_dataframe(df_raw)

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    df_to_save = df_clean.copy()
    df_to_save["data"] = df_to_save["data"].dt.strftime("%Y-%m-%d")
    df_to_save.to_csv(clean_path, sep=";", decimal=",", index=False, encoding="utf-8")

    return DataQualityReport(
        raw_rows=len(df_raw),
        clean_rows=len(df_clean),
        duplicates_removed=dups_removed,
        invalid_rows_removed=invalid_removed,
        output_path=clean_path,
    )


def load_clean_sales(
    clean_path: Path = DEFAULT_CLEAN_PATH,
    raw_path: Path = DEFAULT_RAW_PATH,
) -> pd.DataFrame:
    """Carrega a base limpa respeitando ``sep=';'`` e ``decimal=','`` (gera automaticamente se ausente)."""
    if not clean_path.exists():
        prepare_sales_data(raw_path=raw_path, clean_path=clean_path)

    df = pd.read_csv(
        clean_path,
        sep=";",
        decimal=",",
        parse_dates=["data"],
        encoding="utf-8",
    )
    df["ano_mes"] = df["data"].dt.strftime("%Y-%m")
    return df


if __name__ == "__main__":
    report = prepare_sales_data()
    print(
        f"ETL finalizado: {report.raw_rows} linhas brutas -> {report.clean_rows} limpas "
        f"({report.duplicates_removed} duplicados removidos) em {report.output_path}"
    )
