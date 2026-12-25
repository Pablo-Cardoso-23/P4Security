from pathlib import Path
import pandas as pd
import numpy as np

PASTA_BRUTOS = Path("dados_brutos")
PASTA_SAIDA = Path("dados_tratados/prf_2023_2026")

# Escopo inicial: DF, GO e MG.
# Para processar o Brasil inteiro no futuro, altere para: UFS_ALVO = None
UFS_ALVO = ["DF", "GO", "MG"]

COLUNAS_USE = [
    "id",
    "pesid",
    "data_inversa",
    "dia_semana",
    "horario",
    "uf",
    "br",
    "km",
    "municipio",
    "causa_principal",
    "causa_acidente",
    "ordem_tipo_acidente",
    "tipo_acidente",
    "classificacao_acidente",
    "fase_dia",
    "sentido_via",
    "condicao_metereologica",
    "tipo_pista",
    "tracado_via",
    "uso_solo",
    "id_veiculo",
    "tipo_veiculo",
    "tipo_envolvido",
    "estado_fisico",
    "ilesos",
    "feridos_leves",
    "feridos_graves",
    "mortos",
    "latitude",
    "longitude",
    "regional",
    "delegacia",
    "uop",
]

# Pesos de criticidade por vitima/ocorrencia (ajustaveis conforme negocio)
PESO_BASE = 1
PESO_FERIDO_LEVE = 2
PESO_FERIDO_GRAVE = 5
PESO_MORTO = 10


def carregar_csvs(pasta: Path, ufs_alvo: list[str] | None) -> pd.DataFrame:
    arquivos = sorted(pasta.glob("*.csv"))
    if not arquivos:
        raise FileNotFoundError(f"Nenhum arquivo CSV encontrado em {pasta.resolve()}")

    partes = []
    for arq in arquivos:
        print(f"Lendo: {arq.name}...")
        df = pd.read_csv(
            arq,
            sep=";",
            encoding="latin1",
            decimal=",",
            usecols=lambda c: c.strip().lower() in COLUNAS_USE,
            low_memory=False,
        )

        # Normaliza nomes de coluna por seguranca
        df.columns = [c.strip().lower() for c in df.columns]

        if "uf" in df.columns:
            df["uf"] = df["uf"].astype(str).str.strip().str.upper()
            if ufs_alvo:
                df = df[df["uf"].isin(ufs_alvo)]

        partes.append(df)

    df_total = pd.concat(partes, ignore_index=True)
    print(f"Total de registros brutos (nivel pessoa/causa) filtrados: {len(df_total):,}")
    return df_total


def limpar_e_agregar(df: pd.DataFrame) -> pd.DataFrame:
    # 1. Conversao de tipos numericos de vitimas
    colunas_int = ["ilesos", "feridos_leves", "feridos_graves", "mortos"]
    for col in colunas_int:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int32")

    # Trata km, latitude e longitude (garante float mesmo se houver string residual)
    for col in ["km", "latitude", "longitude"]:
        if col in df.columns:
            if df[col].dtype == "object":
                df[col] = (
                    df[col]
                    .astype(str)
                    .str.replace(",", ".", regex=False)
                    .str.strip()
                )
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "br" in df.columns:
        df["br"] = pd.to_numeric(df["br"], errors="coerce").fillna(0).astype("int16")

    # 2. Data e hora
    df["data_inversa"] = pd.to_datetime(df["data_inversa"], errors="coerce")
    df["horario"] = df["horario"].astype(str).str.strip()
    df["data_hora"] = pd.to_datetime(
        df["data_inversa"].dt.strftime("%Y-%m-%d") + " " + df["horario"],
        errors="coerce",
    )

    # Remove linhas sem id ou sem data valida
    df = df.dropna(subset=["id", "data_hora"]).copy()

    # 3. Prioriza a causa principal e o primeiro tipo de acidente
    if "causa_principal" in df.columns:
        df["_eh_principal"] = (
            df["causa_principal"].astype(str).str.strip().str.lower() == "sim"
        )
    else:
        df["_eh_principal"] = True

    if "ordem_tipo_acidente" in df.columns:
        df["ordem_tipo_acidente"] = pd.to_numeric(
            df["ordem_tipo_acidente"], errors="coerce"
        ).fillna(99)
    else:
        df["ordem_tipo_acidente"] = 99

    df = df.sort_values(
        by=["id", "_eh_principal", "ordem_tipo_acidente"],
        ascending=[True, False, True],
    )

    # 4. Conta veiculos unicos por ocorrencia antes de deduplicar pessoas
    if "id_veiculo" in df.columns:
        qtd_veiculos = (
            df.groupby("id")["id_veiculo"]
            .nunique(dropna=True)
            .rename("qtd_veiculos")
        )
    else:
        qtd_veiculos = None

    # 5. Remove duplicatas da mesma pessoa no mesmo acidente
    if "pesid" in df.columns:
        antes = len(df)
        df = df.drop_duplicates(subset=["id", "pesid"], keep="first")
        removidos = antes - len(df)
        print(f"Duplicatas de (id, pesid) removidas: {removidos:,}")

    # 6. Agrega por sinistro unico ('id')
    agg_dict = {
        "data_hora": "first",
        "data_inversa": "first",
        "dia_semana": "first",
        "horario": "first",
        "uf": "first",
        "br": "first",
        "km": "first",
        "municipio": "first",
        "regional": "first",
        "delegacia": "first",
        "uop": "first",
        "causa_acidente": "first",
        "tipo_acidente": "first",
        "classificacao_acidente": "first",
        "fase_dia": "first",
        "sentido_via": "first",
        "condicao_metereologica": "first",
        "tipo_pista": "first",
        "tracado_via": "first",
        "uso_solo": "first",
        "latitude": "first",
        "longitude": "first",
        "ilesos": "sum",
        "feridos_leves": "sum",
        "feridos_graves": "sum",
        "mortos": "sum",
    }
    agg_dict = {k: v for k, v in agg_dict.items() if k in df.columns}

    df_sinistros = df.groupby("id", as_index=False).agg(agg_dict)

    # Anexa contagem de veiculos unicos
    if qtd_veiculos is not None:
        df_sinistros = df_sinistros.merge(qtd_veiculos, on="id", how="left")
        df_sinistros["qtd_veiculos"] = (
            df_sinistros["qtd_veiculos"].fillna(0).astype("int16")
        )

    # 7. Total de feridos e score de criticidade do sinistro
    df_sinistros["feridos_total"] = (
        df_sinistros.get("feridos_leves", 0)
        + df_sinistros.get("feridos_graves", 0)
    ).astype("int32")

    df_sinistros["score_criticidade"] = (
        PESO_BASE
        + df_sinistros.get("feridos_leves", 0) * PESO_FERIDO_LEVE
        + df_sinistros.get("feridos_graves", 0) * PESO_FERIDO_GRAVE
        + df_sinistros.get("mortos", 0) * PESO_MORTO
    ).astype("int32")

    # 8. Limpeza basica de strings
    colunas_texto = [
        "municipio",
        "regional",
        "delegacia",
        "uop",
        "dia_semana",
        "causa_acidente",
        "tipo_acidente",
        "classificacao_acidente",
        "fase_dia",
        "sentido_via",
        "condicao_metereologica",
        "tipo_pista",
        "tracado_via",
        "uso_solo",
    ]
    for col in colunas_texto:
        if col in df_sinistros.columns:
            df_sinistros[col] = df_sinistros[col].astype(str).str.strip()

    # 9. Filtra coordenadas absurdas fora do territorio brasileiro
    if "latitude" in df_sinistros.columns and "longitude" in df_sinistros.columns:
        lat_valida = df_sinistros["latitude"].between(-34.0, 6.0)
        lon_valida = df_sinistros["longitude"].between(-74.0, -34.0)
        invalidas = (~(lat_valida & lon_valida)).sum()
        print(f"Coordenadas invalidas/ausentes convertidas para NaN: {invalidas:,}")
        df_sinistros.loc[~(lat_valida & lon_valida), ["latitude", "longitude"]] = np.nan

    # Colunas temporais uteis para auditoria e modelagem
    df_sinistros["ano"] = df_sinistros["data_hora"].dt.year.astype("int16")
    df_sinistros["mes"] = df_sinistros["data_hora"].dt.month.astype("int8")

    return df_sinistros


def main() -> None:
    df_bruto = carregar_csvs(PASTA_BRUTOS, UFS_ALVO)
    df_limpo = limpar_e_agregar(df_bruto)

    print(f"\nTotal de sinistros unicos (por id): {len(df_limpo):,}")
    print("\nDistribuicao por UF:")
    print(df_limpo["uf"].value_counts())

    print("\nDistribuicao por Ano:")
    print(df_limpo["ano"].value_counts().sort_index())

    print("\nResumo de vitimas e criticidade:")
    cols_resumo = ["ilesos", "feridos_leves", "feridos_graves", "mortos", "qtd_veiculos", "score_criticidade"]
    cols_resumo = [c for c in cols_resumo if c in df_limpo.columns]
    print(df_limpo[cols_resumo].describe().round(2))

    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    df_limpo.to_parquet(
        PASTA_SAIDA,
        engine="pyarrow",
        index=False,
        partition_cols=["uf"],
        compression="snappy",
    )
    print(f"\nDataset salvo com sucesso em: {PASTA_SAIDA.resolve()}")


if __name__ == "__main__":
    main()
