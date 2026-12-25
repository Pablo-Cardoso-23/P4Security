from pathlib import Path
import pandas as pd

CAMINHO_PARQUET = Path("dados_tratados/prf_2023_2026")


def main() -> None:
    df = pd.read_parquet(CAMINHO_PARQUET)

    # Usa apenas os 3 anos completos (2023-2025) para nao distorcer a comparacao
    df = df[df["ano"].isin([2023, 2024, 2025])].copy()
    df["dia"] = df["data_hora"].dt.day
    df["mes_dia"] = df["data_hora"].dt.strftime("%m-%d")

    # Flag de causa ligada a alcool / substancias
    causa = df["causa_acidente"].astype(str).str.lower()
    df["eh_alcool"] = causa.str.contains(
        "álcool|alcool|embriaguez|substância|substancia",
        regex=True,
        na=False,
    )

    # Classificacao do periodo
    dias_festivos = {"12-24", "12-25", "12-31", "01-01"}
    df["periodo"] = "Restante do ano"
    df.loc[df["mes"] == 11, "periodo"] = "Novembro (outros dias)"
    df.loc[df["mes"] == 12, "periodo"] = "Dezembro (outros dias)"
    df.loc[df["mes_dia"].isin(dias_festivos), "periodo"] = "Natal/Reveillon (24,25,31/12 e 01/01)"

    print("=== 1. COMPARATIVO DE VOLUME DIARIO, CRITICIDADE E ALCOOL (2023-2025) ===")
    dias_distintos = df.groupby("periodo")["data_inversa"].nunique().rename("dias_no_periodo")
    resumo = df.groupby("periodo").agg(
        sinistros=("id", "count"),
        mortos=("mortos", "sum"),
        criticidade_media=("score_criticidade", "mean"),
        taxa_alcool_pct=("eh_alcool", lambda s: s.mean() * 100),
    )
    resumo = resumo.join(dias_distintos)
    resumo["sinistros_por_dia"] = (resumo["sinistros"] / resumo["dias_no_periodo"]).round(2)
    resumo["mortos_por_dia"] = (resumo["mortos"] / resumo["dias_no_periodo"]).round(2)
    resumo["criticidade_media"] = resumo["criticidade_media"].round(2)
    resumo["taxa_alcool_pct"] = resumo["taxa_alcool_pct"].round(2)

    print(
        resumo[
            [
                "dias_no_periodo",
                "sinistros_por_dia",
                "mortos_por_dia",
                "criticidade_media",
                "taxa_alcool_pct",
            ]
        ]
        .sort_values("sinistros_por_dia", ascending=False)
        .to_string()
    )

    print("\n=== 2. TAXA DE ALCOOL E SINISTROS POR MES (2023-2025) ===")
    mensal = df.groupby("mes").agg(
        sinistros=("id", "count"),
        criticidade_media=("score_criticidade", "mean"),
        taxa_alcool_pct=("eh_alcool", lambda s: s.mean() * 100),
    )
    mensal["criticidade_media"] = mensal["criticidade_media"].round(2)
    mensal["taxa_alcool_pct"] = mensal["taxa_alcool_pct"].round(2)
    print(mensal.to_string())

    print("\n=== 3. TOP 10 DIAS DE MAIOR CRITICIDADE MEDIA EM DEZEMBRO (2023-2025) ===")
    dez = df[df["mes"] == 12].groupby("dia").agg(
        sinistros=("id", "count"),
        mortos=("mortos", "sum"),
        criticidade_media=("score_criticidade", "mean"),
        taxa_alcool_pct=("eh_alcool", lambda s: s.mean() * 100),
    )
    dez["criticidade_media"] = dez["criticidade_media"].round(2)
    dez["taxa_alcool_pct"] = dez["taxa_alcool_pct"].round(2)
    print(dez.sort_values("criticidade_media", ascending=False).head(10).to_string())


if __name__ == "__main__":
    main()
