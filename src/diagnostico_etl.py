from pathlib import Path
import pandas as pd

CAMINHO_PARQUET = Path("dados_tratados/prf_2023_2026")


def main() -> None:
    if not CAMINHO_PARQUET.exists():
        raise FileNotFoundError(f"Diretorio nao encontrado: {CAMINHO_PARQUET.resolve()}")

    df = pd.read_parquet(CAMINHO_PARQUET)

    print("=== 1. DIMENSOES E INTEGRIDADE DE CHAVE (SEM DUPLA CONTAGEM) ===")
    total_linhas = len(df)
    ids_unicos = df["id"].nunique(dropna=False)
    duplicados = total_linhas - ids_unicos
    print(f"Total de linhas: {total_linhas:,}")
    print(f"IDs unicos:      {ids_unicos:,}")
    print(f"IDs duplicados:  {duplicados:,} {'(OK)' if duplicados == 0 else '(ALERTA: revisar ETL)'}")

    print("\n=== 2. DISTRIBUICAO POR UF E ANO ===")
    print(pd.crosstab(df["uf"], df["ano"], margins=True))

    print("\n=== 3. VALORES NULOS (% > 0) ===")
    nulos_pct = (df.isna().mean() * 100).round(2)
    nulos_pct = nulos_pct[nulos_pct > 0].sort_values(ascending=False)
    if nulos_pct.empty:
        print("Nenhum valor nulo encontrado.")
    else:
        print(nulos_pct.to_string())

    print("\n=== 4. DISTRIBUICAO DE VITIMAS E CRITICIDADE POR SINISTRO (ID) ===")
    cols_metricas = [
        "ilesos",
        "feridos_leves",
        "feridos_graves",
        "feridos_total",
        "mortos",
        "qtd_veiculos",
        "score_criticidade",
    ]
    cols_metricas = [c for c in cols_metricas if c in df.columns]
    print(df[cols_metricas].describe(percentiles=[0.5, 0.9, 0.95, 0.99]).round(2))

    # Sanidade rapida: extremos de mortos ou veiculos em um unico ID
    if "mortos" in df.columns:
        max_mortos = df.loc[df["mortos"].idxmax(), ["id", "uf", "br", "km", "data_hora", "mortos", "qtd_veiculos"]]
        print("\nSinistro com maior numero de mortos (checar plausibilidade):")
        print(max_mortos.to_string())

    print("\n=== 5. CONSISTENCIA DE FERIDOS_TOTAL ===")
    if {"feridos_leves", "feridos_graves", "feridos_total"}.issubset(df.columns):
        inconsistentes = (df["feridos_total"] != df["feridos_leves"] + df["feridos_graves"]).sum()
        print(f"Registros com soma de feridos divergente: {inconsistentes:,}")

    print("\n=== 6. TOP 10 BRS POR VOLUME E CRITICIDADE ===")
    top_brs = (
        df.groupby(["uf", "br"], as_index=False)
        .agg(
            sinistros=("id", "count"),
            mortos=("mortos", "sum"),
            feridos=("feridos_total", "sum"),
            criticidade_total=("score_criticidade", "sum"),
        )
        .sort_values("criticidade_total", ascending=False)
        .head(10)
    )
    print(top_brs.to_string(index=False))

    print("\n=== 7. TOP 10 UOPS COM MAIS SINISTROS ===")
    if "uop" in df.columns:
        top_uops = (
            df.groupby(["uf", "delegacia", "uop"], as_index=False)
            .agg(
                sinistros=("id", "count"),
                mortos=("mortos", "sum"),
                criticidade_media=("score_criticidade", "mean"),
            )
            .sort_values("sinistros", ascending=False)
            .head(10)
        )
        top_uops["criticidade_media"] = top_uops["criticidade_media"].round(2)
        print(top_uops.to_string(index=False))

    print("\n=== 8. COORDENADAS E USO DO SOLO ===")
    if {"latitude", "longitude"}.issubset(df.columns):
        sem_coord = df["latitude"].isna().sum()
        print(f"Registros sem lat/lon validos: {sem_coord:,} ({sem_coord / total_linhas * 100:.2f}%)")
    if "uso_solo" in df.columns:
        print("\nUso do solo:")
        print(df["uso_solo"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
