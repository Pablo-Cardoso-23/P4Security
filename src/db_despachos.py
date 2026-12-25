from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
ARQUIVO_BANCO = ROOT_DIR / "data" / "despachos.db"

STATUS_PENDENTE = "Pendente"
STATUS_DELEGADA = "Delegada"

COLUNAS_HISTORICO = [
    "id",
    "data_cenario",
    "turno_6h",
    "uf",
    "modo_bases",
    "n_viaturas",
    "id_base",
    "status",
    "atualizado_em",
]


def _conectar(caminho_banco: Path = ARQUIVO_BANCO) -> sqlite3.Connection:
    caminho_banco.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(caminho_banco)


def inicializar_banco(caminho_banco: Path = ARQUIVO_BANCO) -> Path:
    """Cria o diretório e a tabela despachos no SQLite caso não existam."""
    with _conectar(caminho_banco) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS despachos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                data_cenario TEXT NOT NULL,
                turno_6h INTEGER NOT NULL,
                uf TEXT NOT NULL,
                modo_bases TEXT NOT NULL,
                n_viaturas INTEGER NOT NULL,
                id_base TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('Pendente', 'Delegada')),
                atualizado_em TEXT NOT NULL,
                UNIQUE (data_cenario, turno_6h, uf, modo_bases, n_viaturas, id_base)
            )
            """
        )
        conn.commit()
    return caminho_banco


def _normalizar_cenario(cenario: dict[str, Any]) -> tuple[str, int, str, str, int]:
    data_val = cenario["data_cenario"]
    data_str = data_val.isoformat() if hasattr(data_val, "isoformat") else str(data_val)
    return (
        data_str,
        int(cenario["turno_6h"]),
        str(cenario["uf"]).strip().upper(),
        str(cenario["modo_bases"]).strip().lower(),
        int(cenario["n_viaturas"]),
    )


def salvar_delegacao(
    cenario: dict[str, Any],
    id_base: str,
    delegada: bool,
    caminho_banco: Path = ARQUIVO_BANCO,
) -> None:
    """Persiste ou atualiza o status de delegação de uma base no cenário informado."""
    inicializar_banco(caminho_banco)
    data_cenario, turno_6h, uf, modo_bases, n_viaturas = _normalizar_cenario(cenario)
    status = STATUS_DELEGADA if delegada else STATUS_PENDENTE
    atualizado_em = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with _conectar(caminho_banco) as conn:
        conn.execute(
            """
            INSERT INTO despachos (
                data_cenario, turno_6h, uf, modo_bases, n_viaturas,
                id_base, status, atualizado_em
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (data_cenario, turno_6h, uf, modo_bases, n_viaturas, id_base)
            DO UPDATE SET
                status = excluded.status,
                atualizado_em = excluded.atualizado_em
            """,
            (
                data_cenario,
                turno_6h,
                uf,
                modo_bases,
                n_viaturas,
                str(id_base),
                status,
                atualizado_em,
            ),
        )
        conn.commit()


def carregar_delegacoes_cenario(
    cenario: dict[str, Any],
    caminho_banco: Path = ARQUIVO_BANCO,
) -> set[str]:
    """Retorna o conjunto de id_base com status 'Delegada' para o cenário."""
    inicializar_banco(caminho_banco)
    data_cenario, turno_6h, uf, modo_bases, n_viaturas = _normalizar_cenario(cenario)

    with _conectar(caminho_banco) as conn:
        cursor = conn.execute(
            """
            SELECT id_base
            FROM despachos
            WHERE data_cenario = ?
              AND turno_6h = ?
              AND uf = ?
              AND modo_bases = ?
              AND n_viaturas = ?
              AND status = ?
            """,
            (data_cenario, turno_6h, uf, modo_bases, n_viaturas, STATUS_DELEGADA),
        )
        return {str(row[0]) for row in cursor.fetchall()}


def listar_historico_despachos(
    limite: int = 50,
    caminho_banco: Path = ARQUIVO_BANCO,
) -> pd.DataFrame:
    """Retorna os últimos registros salvos na tabela despachos."""
    inicializar_banco(caminho_banco)
    limite_seguro = max(1, int(limite))

    with _conectar(caminho_banco) as conn:
        df = pd.read_sql_query(
            """
            SELECT
                id,
                data_cenario,
                turno_6h,
                uf,
                modo_bases,
                n_viaturas,
                id_base,
                status,
                atualizado_em
            FROM despachos
            ORDER BY atualizado_em DESC, id DESC
            LIMIT ?
            """,
            conn,
            params=(limite_seguro,),
        )

    if df.empty:
        return pd.DataFrame(columns=COLUNAS_HISTORICO)
    return df
