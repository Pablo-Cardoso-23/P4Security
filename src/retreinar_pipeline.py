from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
PASTA_SRC = ROOT_DIR / "src"
PASTA_MODELOS = ROOT_DIR / "models"
PASTA_HISTORICO = PASTA_MODELOS / "historico"
PASTA_DADOS_TRATADOS = ROOT_DIR / "dados_tratados" / "prf_2023_2026"

ARQUIVO_MODELO = PASTA_MODELOS / "lgbm_risco_prf.joblib"
ARQUIVO_METADADOS = PASTA_MODELOS / "metadados_modelo.json"

ETAPAS_PIPELINE = [
    ("ETL da base PRF", PASTA_SRC / "etl.py"),
    ("Geração de variáveis (5 km x 6 h)", PASTA_SRC / "features.py"),
    ("Treinamento e avaliação LightGBM", PASTA_SRC / "modelagem.py"),
]


def proxima_versao(versao_atual: str | None) -> str:
    """Incrementa a minor version no formato vX.Y. Sem versão anterior, inicia em v1.0."""
    if not versao_atual:
        return "v1.0"
    match = re.match(r"^v(\d+)\.(\d+)$", str(versao_atual).strip())
    if not match:
        return "v1.0"
    major, minor = int(match.group(1)), int(match.group(2))
    return f"v{major}.{minor + 1}"


def ler_versao_atual(caminho_metadados: Path = ARQUIVO_METADADOS) -> str | None:
    if not caminho_metadados.exists():
        return None
    with open(caminho_metadados, "r", encoding="utf-8") as f:
        dados = json.load(f)
    return dados.get("versao_modelo")


def realizar_backup_modelo(
    caminho_modelo: Path = ARQUIVO_MODELO,
    pasta_historico: Path = PASTA_HISTORICO,
) -> Path | None:
    """Salva uma cópia versionada com timestamp antes de sobrescrever o modelo atual."""
    if not caminho_modelo.exists():
        return None
    pasta_historico.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    destino = pasta_historico / f"{caminho_modelo.stem}_{timestamp}{caminho_modelo.suffix}"
    shutil.copy2(caminho_modelo, destino)
    return destino


def extrair_resumo_base_tratada(pasta_dados: Path = PASTA_DADOS_TRATADOS) -> tuple[str | None, int]:
    """Lê dados_tratados/prf_2023_2026 e retorna (data_corte_iso, total_sinistros_unicos)."""
    if not pasta_dados.exists():
        raise FileNotFoundError(
            f"Base tratada não encontrada em {pasta_dados.resolve()}. Execute src/etl.py primeiro."
        )

    df = pd.read_parquet(pasta_dados, columns=["id", "data_inversa", "data_hora"])
    total_sinistros = int(df["id"].nunique())

    if "data_inversa" in df.columns and df["data_inversa"].notna().any():
        data_max = pd.to_datetime(df["data_inversa"], errors="coerce").max()
    else:
        data_max = pd.to_datetime(df["data_hora"], errors="coerce").max()

    data_corte = data_max.strftime("%Y-%m-%d") if pd.notna(data_max) else None
    return data_corte, total_sinistros


def atualizar_metadados_versionamento(
    versao_nova: str,
    caminho_metadados: Path = ARQUIVO_METADADOS,
    pasta_dados: Path = PASTA_DADOS_TRATADOS,
    data_treinamento: str | None = None,
) -> dict:
    """Atualiza models/metadados_modelo.json com versão, timestamp e estatísticas da base."""
    if not caminho_metadados.exists():
        raise FileNotFoundError(
            f"Arquivo de metadados não encontrado em {caminho_metadados.resolve()}."
        )

    with open(caminho_metadados, "r", encoding="utf-8") as f:
        metadados = json.load(f)

    data_corte, total_sinistros = extrair_resumo_base_tratada(pasta_dados)
    ts_treino = data_treinamento or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    metadados["versao_modelo"] = versao_nova
    metadados["data_treinamento"] = ts_treino
    metadados["data_corte_dados"] = data_corte
    metadados["total_sinistros_base"] = total_sinistros

    with open(caminho_metadados, "w", encoding="utf-8") as f:
        json.dump(metadados, f, ensure_ascii=False, indent=2)

    return metadados


def executar_etapa(nome: str, script: Path) -> None:
    if not script.exists():
        raise FileNotFoundError(f"Script da etapa '{nome}' não encontrado: {script}")
    print(f"[PIPELINE] Iniciando etapa: {nome} ({script.name})")
    subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT_DIR,
        check=True,
    )
    print(f"[PIPELINE] Etapa concluída: {nome}")


def executar_retreinamento() -> dict:
    versao_anterior = ler_versao_atual()
    versao_nova = proxima_versao(versao_anterior)

    # Etapas 1 e 2: ETL e geracao de features
    executar_etapa(*ETAPAS_PIPELINE[0])
    executar_etapa(*ETAPAS_PIPELINE[1])

    # Backup do modelo atual antes de sobrescrever em src/modelagem.py
    backup = realizar_backup_modelo()
    if backup is not None:
        print(f"[PIPELINE] Cópia de segurança salva em: {backup.relative_to(ROOT_DIR)}")

    # Etapa 3: Treinamento do modelo
    executar_etapa(*ETAPAS_PIPELINE[2])

    # Atualizacao dos metadados de versionamento
    metadados = atualizar_metadados_versionamento(versao_nova=versao_nova)
    print(
        f"[PIPELINE] Modelo atualizado para {metadados['versao_modelo']} | "
        f"Treinado em: {metadados['data_treinamento']} | "
        f"Dados até: {metadados['data_corte_dados']} | "
        f"Sinistros únicos: {metadados['total_sinistros_base']:,}"
    )
    return metadados


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Orquestra o retreinamento completo e o versionamento do modelo P4Security."
    )
    parser.add_argument(
        "--apenas-metadados",
        action="store_true",
        help="Atualiza apenas os campos de versionamento em models/metadados_modelo.json sem reexecutar o treino.",
    )
    args = parser.parse_args()

    if args.apenas_metadados:
        versao_atual = ler_versao_atual() or "v1.0"
        mtime_modelo = (
            datetime.fromtimestamp(ARQUIVO_MODELO.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            if ARQUIVO_MODELO.exists()
            else None
        )
        metadados = atualizar_metadados_versionamento(
            versao_nova=versao_atual,
            data_treinamento=mtime_modelo,
        )
        print(
            f"[METADADOS] Versão {metadados['versao_modelo']} | "
            f"Treinado em: {metadados['data_treinamento']} | "
            f"Dados até: {metadados['data_corte_dados']} | "
            f"Sinistros únicos: {metadados['total_sinistros_base']:,}"
        )
        return

    executar_retreinamento()


if __name__ == "__main__":
    main()
