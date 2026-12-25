from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px


CAMINHO_PARQUET = Path("dados_tratados/prf_2023_2026")
PASTA_SAIDA = Path("relatorios/eda")
DATA_LIMITE_2026 = pd.Timestamp("2026-10-31 23:59:59")

ORDEM_DIAS = [
    "segunda-feira",
    "terça-feira",
    "quarta-feira",
    "quinta-feira",
    "sexta-feira",
    "sábado",
    "domingo",
]


def carregar_dados() -> pd.DataFrame:
    if not CAMINHO_PARQUET.exists():
        raise FileNotFoundError(f"Diretorio nao encontrado: {CAMINHO_PARQUET.resolve()}")

    df = pd.read_parquet(CAMINHO_PARQUET)
    df = df[df["data_hora"] <= DATA_LIMITE_2026].copy()

    # Extracao temporal
    df["hora"] = df["data_hora"].dt.hour.astype("int8")
    df["turno_6h"] = (df["hora"] // 6).map(
        {
            0: "00h-05h (Madrugada)",
            1: "06h-11h (Manha)",
            2: "12h-17h (Tarde)",
            3: "18h-23h (Noite)",
        }
    )

    # Normaliza dia da semana em portugues usando o weekday numerico (evita problemas de acentuacao)
    mapa_dias = {
        0: "segunda-feira",
        1: "terça-feira",
        2: "quarta-feira",
        3: "quinta-feira",
        4: "sexta-feira",
        5: "sábado",
        6: "domingo",
    }
    df["dia_semana_norm"] = df["data_hora"].dt.weekday.map(mapa_dias)

    # Segmento de 5 km para analise de concentracao espacial (Pareto)
    df_km = df.dropna(subset=["km"]).copy()
    df_km["faixa_km_5"] = (df_km["km"] // 5) * 5
    df_km["trecho_5km"] = (
        df_km["uf"].astype(str)
        + "_BR"
        + df_km["br"].astype(str).str.zfill(3)
        + "_KM"
        + df_km["faixa_km_5"].astype(int).astype(str).str.zfill(3)
    )
    return df, df_km


def imprimir_resumo_terminal(df: pd.DataFrame, df_km: pd.DataFrame) -> None:
    print("=== 1. COMPARACAO JUSTA JAN-OUT (2023-2026) ===")
    df_jan_out = df[df["mes"] <= 10]
    comp = (
        df_jan_out.groupby(["ano", "uf"], as_index=False)
        .agg(sinistros=("id", "count"), criticidade=("score_criticidade", "sum"))
        .pivot(index="ano", columns="uf", values="sinistros")
    )
    comp["TOTAL_JAN_OUT"] = comp.sum(axis=1)
    print(comp.to_string())

    print("\n=== 2. DISTRIBUICAO POR TURNO DE 6 HORAS ===")
    turnos = (
        df.groupby("turno_6h", as_index=False)
        .agg(
            sinistros=("id", "count"),
            mortos=("mortos", "sum"),
            criticidade_media=("score_criticidade", "mean"),
        )
        .sort_values("sinistros", ascending=False)
    )
    turnos["criticidade_media"] = turnos["criticidade_media"].round(2)
    print(turnos.to_string(index=False))

    print("\n=== 3. CONCENTRACAO ESPACIAL (PARETO - TRECHOS DE 5 KM) ===")
    trechos = (
        df_km.groupby(["trecho_5km", "uf", "br"], as_index=False)
        .agg(
            sinistros=("id", "count"),
            mortos=("mortos", "sum"),
            criticidade_total=("score_criticidade", "sum"),
        )
        .sort_values("criticidade_total", ascending=False)
    )
    trechos["pct_acum_criticidade"] = (
        trechos["criticidade_total"].cumsum() / trechos["criticidade_total"].sum() * 100
    )

    total_trechos = len(trechos)
    top_10_pct = max(1, int(total_trechos * 0.10))
    cobertura_10 = trechos.iloc[top_10_pct - 1]["pct_acum_criticidade"]
    print(f"Total de trechos de 5 km com sinistro: {total_trechos:,}")
    print(
        f"Os 10% trechos mais criticos ({top_10_pct} trechos) concentram "
        f"{cobertura_10:.1f}% de toda a criticidade."
    )

    print("\nTop 10 trechos de 5 km (geral DF/GO/MG):")
    print(
        trechos[
            ["trecho_5km", "sinistros", "mortos", "criticidade_total"]
        ]
        .head(10)
        .to_string(index=False)
    )

    print("\n=== 4. USO DO SOLO VS SEVERIDADE ===")
    if "uso_solo" in df.columns:
        solo = (
            df.groupby("uso_solo", as_index=False)
            .agg(
                sinistros=("id", "count"),
                mortos=("mortos", "sum"),
                criticidade_media=("score_criticidade", "mean"),
                taxa_letalidade_pct=("mortos", lambda s: (s > 0).mean() * 100),
            )
        )
        solo["criticidade_media"] = solo["criticidade_media"].round(2)
        solo["taxa_letalidade_pct"] = solo["taxa_letalidade_pct"].round(2)
        print(solo.to_string(index=False))


def gerar_graficos_html(df: pd.DataFrame, df_km: pd.DataFrame) -> None:
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

    # 1. Evolucao mensal comparando anos ate outubro
    mensal = (
        df[df["mes"] <= 10]
        .groupby(["ano", "mes"], as_index=False)
        .agg(sinistros=("id", "count"))
    )
    mensal["ano"] = mensal["ano"].astype(str)
    fig1 = px.line(
        mensal,
        x="mes",
        y="sinistros",
        color="ano",
        markers=True,
        title="Sinistros por Mes (Jan-Out: 2023 a 2026) - DF, GO e MG",
        labels={"mes": "Mes", "sinistros": "Sinistros Unicos", "ano": "Ano"},
        template="plotly_white",
    )
    fig1.update_xaxes(dtick=1)
    fig1.write_html(PASTA_SAIDA / "01_sazonalidade_mensal_jan_out.html")

    # 2. Heatmap Dia da Semana x Hora
    heat = (
        df.groupby(["dia_semana_norm", "hora"], as_index=False)
        .agg(sinistros=("id", "count"))
        .pivot(index="dia_semana_norm", columns="hora", values="sinistros")
        .reindex(ORDEM_DIAS)
        .fillna(0)
    )
    fig2 = px.imshow(
        heat,
        aspect="auto",
        color_continuous_scale="YlOrRd",
        title="Concentracao de Sinistros: Dia da Semana vs Hora do Dia",
        labels={"x": "Hora", "y": "Dia da Semana", "color": "Sinistros"},
        template="plotly_white",
    )
    fig2.write_html(PASTA_SAIDA / "02_heatmap_dia_hora.html")

    # 3. Top 20 trechos de 5 km (criticidade total)
    top20 = (
        df_km.groupby(["trecho_5km", "uf"], as_index=False)
        .agg(
            sinistros=("id", "count"),
            mortos=("mortos", "sum"),
            criticidade_total=("score_criticidade", "sum"),
        )
        .sort_values("criticidade_total", ascending=False)
        .head(20)
    )
    fig3 = px.bar(
        top20,
        x="criticidade_total",
        y="trecho_5km",
        color="uf",
        orientation="h",
        hover_data=["sinistros", "mortos"],
        title="Top 20 Trechos de 5 km por Criticidade Total (2023 - Out/2026)",
        labels={
            "criticidade_total": "Criticidade Total",
            "trecho_5km": "Trecho (UF_BR_KM)",
            "uf": "UF",
        },
        template="plotly_white",
    )
    fig3.update_layout(yaxis={"categoryorder": "total ascending"})
    fig3.write_html(PASTA_SAIDA / "03_top20_trechos_5km.html")

    # 4. Mapa de criticidade dos trechos (coordenada media por trecho de 5 km)
    mapa_trechos = (
        df_km.groupby(["trecho_5km", "uf", "br", "uso_solo"], as_index=False)
        .agg(
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
            sinistros=("id", "count"),
            mortos=("mortos", "sum"),
            criticidade_total=("score_criticidade", "sum"),
        )
        .dropna(subset=["latitude", "longitude"])
    )
    fig4 = px.scatter_map(
        mapa_trechos,
        lat="latitude",
        lon="longitude",
        size="criticidade_total",
        color="uf",
        hover_name="trecho_5km",
        hover_data=["sinistros", "mortos", "criticidade_total", "uso_solo"],
        size_max=28,
        zoom=5.3,
        map_style="open-street-map",
        title="Mapa de Criticidade por Trecho de 5 km (DF, GO e MG)",
    )
    fig4.write_html(PASTA_SAIDA / "04_mapa_criticidade_trechos.html")

    print(f"\nGraficos interativos salvos em: {PASTA_SAIDA.resolve()}")


def main() -> None:
    df, df_km = carregar_dados()
    imprimir_resumo_terminal(df, df_km)
    gerar_graficos_html(df, df_km)


if __name__ == "__main__":
    main()
