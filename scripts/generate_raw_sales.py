"""Gerador determinístico da base bruta ``data/raw/sales.csv`` com anomalias reais de negócio.

Simula extrações operacionais de um e-commerce brasileiro ao longo de 2025 contendo
inconsistências propositais para validação da camada de limpeza (ETL):
- Datas em múltiplos formatos (``YYYY-MM-DD``, ``DD/MM/YYYY`` e ``YYYY/MM/DD``);
- Status escritos com variações de caixa, acentuação e sinônimos operacionais;
- Espaços excedentes em categorias e cidades;
- Registros duplicados de pedidos reenviados por falha de integração.
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

CATALOG: dict[str, list[tuple[str, float, float]]] = {
    "Eletrônicos": [
        ("Fone Bluetooth ANC", 189.90, 429.90),
        ("Smartwatch Fit Pro", 349.00, 799.00),
        ("Caixa de Som Portátil", 159.90, 389.00),
        ("Carregador Turbo GaN", 89.90, 179.90),
    ],
    "Informática": [
        ("Teclado Mecânico RGB", 229.90, 549.90),
        ("Mouse Sem Fio Ergonômico", 119.90, 299.90),
        ("Monitor IPS 27 Pol", 899.00, 1599.00),
        ("SSD NVMe 1TB", 379.00, 629.00),
    ],
    "Casa e Decoração": [
        ("Luminária de Mesa LED", 95.00, 210.00),
        ("Cafeteira Expresso Compacta", 329.00, 689.00),
        ("Cadeira Escritório Mesh", 540.00, 1190.00),
        ("Organizador Modular Bambu", 64.90, 149.90),
    ],
    "Livros": [
        ("Engenharia de Dados com Python", 79.90, 139.90),
        ("IA Aplicada a Negócios", 69.90, 124.90),
        ("Estatística Prática para Data Science", 84.90, 149.00),
        ("Arquitetura Limpa em Software", 74.90, 132.00),
    ],
    "Esporte e Lazer": [
        ("Tênis Running Performance", 279.90, 599.90),
        ("Mochila Impermeável 30L", 149.90, 319.90),
        ("Garrafa Térmica Inox 1L", 79.90, 159.90),
        ("Kit Elásticos Treino Funcional", 59.90, 129.90),
    ],
}

CITIES_WEIGHTED: list[tuple[str, int]] = [
    ("São Paulo", 26),
    ("Belo Horizonte", 16),
    ("Curitiba", 14),
    ("Porto Alegre", 11),
    ("Recife", 9),
    ("Brasília", 8),
    ("Salvador", 6),
    ("Florianópolis", 5),
    ("Goiânia", 3),
    ("Fortaleza", 2),
]

STATUS_VARIANTS: list[tuple[list[str], int]] = [
    (["concluido", "Concluído", "CONCLUIDO", "finalizado", "Finalizado", "entregue"], 76),
    (["cancelado", "Cancelado", "CANCELADO", "estornado"], 14),
    (["pendente", "Pendente", "em processamento", "aguardando pagamento"], 10),
]


def _format_dirty_date(d: date, rng: random.Random) -> str:
    fmt_choice = rng.random()
    if fmt_choice < 0.58:
        return d.strftime("%Y-%m-%d")
    if fmt_choice < 0.88:
        return d.strftime("%d/%m/%Y")
    return f" {d.strftime('%Y/%m/%d')} "


def _inject_text_noise(text: str, rng: random.Random) -> str:
    r = rng.random()
    if r < 0.10:
        return f"  {text} "
    if r < 0.16:
        return text.upper()
    return text


def generate_raw_dataset(output_path: Path, n_unique_orders: int = 1200, seed: int = 42) -> Path:
    """Gera o arquivo ``sales.csv`` bruto de forma 100% determinística."""
    rng = random.Random(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cities, city_weights = zip(*CITIES_WEIGHTED)
    status_groups, status_weights = zip(*STATUS_VARIANTS)
    categories = list(CATALOG.keys())
    category_weights = [28, 25, 18, 15, 14]

    start_date = date(2025, 1, 1)
    # Pesos mensais simulando sazonalidade do varejo (pico em novembro/dezembro)
    month_offsets = [
        (1, 31, 7),
        (32, 59, 7),
        (60, 90, 8),
        (91, 120, 8),
        (121, 151, 9),
        (152, 181, 9),
        (182, 212, 8),
        (213, 243, 9),
        (244, 273, 9),
        (274, 304, 10),
        (305, 334, 14),
        (335, 365, 13),
    ]
    m_ranges = [(a, b) for a, b, _ in month_offsets]
    m_weights = [w for _, _, w in month_offsets]

    customers = [f"CLI-{idx:04d}" for idx in range(1, 211)]
    rows: list[list[str]] = []

    for order_num in range(1, n_unique_orders + 1):
        order_id = f"PED-{order_num:04d}"
        day_min, day_max = rng.choices(m_ranges, weights=m_weights, k=1)[0]
        order_date = start_date + timedelta(days=rng.randint(day_min - 1, day_max - 1))

        category = rng.choices(categories, weights=category_weights, k=1)[0]
        product_name, p_min, p_max = rng.choice(CATALOG[category])
        unit_price = round(rng.uniform(p_min, p_max), 2)
        quantity = rng.choices([1, 2, 3, 4, 5], weights=[42, 28, 16, 9, 5], k=1)[0]

        city = rng.choices(cities, weights=city_weights, k=1)[0]
        customer = rng.choice(customers)
        status_pool = rng.choices(status_groups, weights=status_weights, k=1)[0]
        raw_status = rng.choice(status_pool)

        rows.append([
            order_id,
            _format_dirty_date(order_date, rng),
            customer,
            _inject_text_noise(city, rng),
            _inject_text_noise(category, rng),
            product_name,
            str(quantity),
            f"{unit_price:.2f}",
            _inject_text_noise(raw_status, rng),
        ])

    # Injeta 48 registros duplicados (alguns idênticos e alguns com espaçamento extra)
    duplicates = rng.sample(rows, k=48)
    all_rows = rows + duplicates
    rng.shuffle(all_rows)

    header = [
        "id_pedido",
        "data",
        "cliente",
        "cidade",
        "categoria",
        "produto",
        "quantidade",
        "preco_unitario",
        "status",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, delimiter=",")
        writer.writerow(header)
        writer.writerows(all_rows)

    return output_path


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    target_csv = project_root / "data" / "raw" / "sales.csv"
    generate_raw_dataset(target_csv)
    print(f"Base bruta gerada com sucesso em: {target_csv}")
