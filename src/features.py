from pathlib import Path
import numpy as np
import pandas as pd

try:
    import holidays
except ImportError as exc:
    raise ImportError(
        "A biblioteca 'holidays' e necessaria para feriados moveis (Carnaval, Semana Santa, etc.). "
        "Instale com: pip install holidays"
    ) from exc


PASTA_ENTRADA = Path("dados_tratados/prf_2023_2026")
PASTA_SAIDA = Path("dados_tratados/matriz_features_5km_6h")

DATA_INICIO = pd.Timestamp("2023-01-01 00:00:00")
DATA_FIM = pd.Timestamp("2026-10-31 23:59:59")

TAMANHO_TRECHO_KM = 5
HORAS_TURNO = 6
MIN_SINISTROS_TRECHO = 1


def obter_feriados_br(anos: list[int]) -> set:
    feriados_br = holidays.Brazil(years=anos)
    return set(feriados_br.keys())


def calcular_moda(serie: pd.Series, fallback: str = "DESCONHECIDO") -> str:
    s = serie.dropna().astype(str).str.strip()
    s = s[(s != "") & (s.str.lower() != "nan")]
    if s.empty:
        return fallback
    return s.mode().iloc[0]


def carregar_e_discretizar(pasta: Path) -> pd.DataFrame:
    if not pasta.exists():
        raise FileNotFoundError(f"Diretorio nao encontrado: {pasta.resolve()}")

    df = pd.read_parquet(pasta)
    df = df[(df["data_hora"] >= DATA_INICIO) & (df["data_hora"] <= DATA_FIM)].copy()

    # Remove linhas residuais sem km (cerca de 0,15% no diagnostico)
    antes = len(df)
    df = df.dropna(subset=["km", "br"]).copy()
    print(f"Registros removidos sem km/br: {antes - len(df):,}")

    # Discretizacao espacial em trechos de 5 km
    df["faixa_km_5"] = ((df["km"] // TAMANHO_TRECHO_KM) * TAMANHO_TRECHO_KM).astype("int16")
    df["trecho_5km"] = (
        df["uf"].astype(str)
        + "_BR"
        + df["br"].astype(int).astype(str).str.zfill(3)
        + "_KM"
        + df["faixa_km_5"].astype(str).str.zfill(3)
    )

    # Discretizacao temporal em turnos de 6 horas
    df["hora"] = df["data_hora"].dt.hour.astype("int8")
    df["turno_6h"] = (df["hora"] // HORAS_TURNO).astype("int8")
    df["data_ref"] = df["data_hora"].dt.floor("D")
    df["janela_ts"] = df["data_ref"] + pd.to_timedelta(df["turno_6h"] * HORAS_TURNO, unit="h")

    return df


def construir_tabela_trechos(df: pd.DataFrame) -> pd.DataFrame:
    # Mantem atributos estaticos (moda ou media) para preencher corretamente a classe negativa
    contagem = df.groupby("trecho_5km")["id"].count()
    trechos_validos = contagem[contagem >= MIN_SINISTROS_TRECHO].index
    df_f = df[df["trecho_5km"].isin(trechos_validos)].copy()

    agg_spec = {
        "uf": ("uf", "first"),
        "br": ("br", "first"),
        "faixa_km_5": ("faixa_km_5", "first"),
        "latitude": ("latitude", "mean"),
        "longitude": ("longitude", "mean"),
        "regional": ("regional", calcular_moda),
        "delegacia": ("delegacia", calcular_moda),
        "uop": ("uop", calcular_moda),
        "uso_solo": ("uso_solo", calcular_moda),
        "tipo_pista": ("tipo_pista", calcular_moda),
        "tracado_via": ("tracado_via", calcular_moda),
    }

    # Mantem apenas colunas existentes
    agg_spec = {k: v for k, v in agg_spec.items() if v[0] in df_f.columns}
    trechos = df_f.groupby("trecho_5km", as_index=False).agg(**agg_spec)

    trechos["br"] = trechos["br"].astype("int16")
    trechos["faixa_km_5"] = trechos["faixa_km_5"].astype("int16")
    trechos["latitude"] = trechos["latitude"].astype("float32")
    trechos["longitude"] = trechos["longitude"].astype("float32")

    return trechos


def construir_calendario_turnos(inicio: pd.Timestamp, fim: pd.Timestamp) -> pd.DataFrame:
    datas = pd.date_range(start=inicio.floor("D"), end=fim.floor("D"), freq="D")
    turnos = np.array([0, 1, 2, 3], dtype="int8")

    cal = pd.DataFrame(
        {
            "data_ref": np.repeat(datas, len(turnos)),
            "turno_6h": np.tile(turnos, len(datas)),
        }
    )
    cal["janela_ts"] = cal["data_ref"] + pd.to_timedelta(cal["turno_6h"] * HORAS_TURNO, unit="h")

    # Features temporais basicas
    cal["ano"] = cal["data_ref"].dt.year.astype("int16")
    cal["mes"] = cal["data_ref"].dt.month.astype("int8")
    cal["dia"] = cal["data_ref"].dt.day.astype("int8")
    cal["dia_semana_num"] = cal["data_ref"].dt.weekday.astype("int8")
    cal["semana_ano"] = cal["data_ref"].dt.isocalendar().week.astype("int8")
    cal["eh_fim_de_semana"] = (cal["dia_semana_num"] >= 5).astype("int8")

    # Fase do dia deterministica pelo turno de 6h
    mapa_fase = {
        0: "Plena Noite",
        1: "Pleno dia",
        2: "Pleno dia",
        3: "Anoitecer/Noite",
    }
    cal["fase_dia_turno"] = cal["turno_6h"].map(mapa_fase)

    # Feriados nacionais (fixos + moveis)
    anos_cal = sorted(cal["ano"].unique().tolist())
    feriados_set = obter_feriados_br(anos_cal)
    data_date = cal["data_ref"].dt.date
    data_amanha = (cal["data_ref"] + pd.Timedelta(days=1)).dt.date

    cal["eh_feriado"] = data_date.isin(feriados_set).astype("int8")
    cal["eh_vespera_feriado"] = (
        data_amanha.isin(feriados_set) & (~data_date.isin(feriados_set))
    ).astype("int8")

    # Flags calibradas pela analise exploratoria de 2023-2025:
    mes_dia = cal["data_ref"].dt.strftime("%m-%d")

    # 1. Datas festivas (salto para 10,52% de taxa de alcool)
    cal["eh_data_festiva"] = mes_dia.isin({"12-24", "12-25", "12-31", "01-01"}).astype("int8")

    # 2. Exodo de fim de ano (picos de deslocamento antes de Natal e Reveillon)
    exodo_natal = (cal["mes"] == 12) & (cal["dia"].between(18, 23))
    exodo_reveillon = (cal["mes"] == 12) & (cal["dia"].between(27, 29))
    cal["eh_exodo_fim_ano"] = (exodo_natal | exodo_reveillon).astype("int8")

    # 3. Alta temporada / ferias escolares (Jan, Jul e Dez)
    cal["eh_alta_temporada"] = cal["mes"].isin([1, 7, 12]).astype("int8")

    return cal


def agregar_alvos_por_janela(df: pd.DataFrame) -> pd.DataFrame:
    alvos = (
        df.groupby(["trecho_5km", "janela_ts"], as_index=False)
        .agg(
            qtd_sinistros=("id", "count"),
            mortos_janela=("mortos", "sum"),
            feridos_janela=("feridos_total", "sum"),
            score_criticidade_sum=("score_criticidade", "sum"),
        )
    )
    alvos["qtd_sinistros"] = alvos["qtd_sinistros"].astype("int16")
    alvos["mortos_janela"] = alvos["mortos_janela"].astype("int16")
    alvos["feridos_janela"] = alvos["feridos_janela"].astype("int16")
    alvos["score_criticidade_sum"] = alvos["score_criticidade_sum"].astype("float32")
    return alvos


def salvar_matriz_por_uf(
    trechos: pd.DataFrame,
    calendario: pd.DataFrame,
    alvos: pd.DataFrame,
    pasta_saida: Path,
) -> None:
    pasta_saida.mkdir(parents=True, exist_ok=True)
    total_linhas = 0
    total_positivos = 0

    for uf, df_trechos_uf in trechos.groupby("uf"):
        # Produto cartesiano controlado por UF (evita estourar RAM)
        chaves_trecho = df_trechos_uf["trecho_5km"].to_numpy()
        chaves_tempo = calendario["janela_ts"].to_numpy()

        grade = pd.DataFrame(
            {
                "trecho_5km": np.repeat(chaves_trecho, len(chaves_tempo)),
                "janela_ts": np.tile(chaves_tempo, len(chaves_trecho)),
            }
        )

        # Junta alvos da UF e preenche periodos sem sinistro com zero
        alvos_uf = alvos[alvos["trecho_5km"].isin(chaves_trecho)]
        grade = grade.merge(alvos_uf, on=["trecho_5km", "janela_ts"], how="left")

        for col in ["qtd_sinistros", "mortos_janela", "feridos_janela"]:
            grade[col] = grade[col].fillna(0).astype("int16")
        grade["score_criticidade_sum"] = grade["score_criticidade_sum"].fillna(0.0).astype("float32")

        # Targets para modelagem
        grade["tem_sinistro"] = (grade["qtd_sinistros"] > 0).astype("int8")
        grade["score_log1p"] = np.log1p(grade["score_criticidade_sum"]).astype("float32")

        # Junta atributos estaticos do trecho e calendario
        grade = grade.merge(df_trechos_uf, on="trecho_5km", how="left")
        grade = grade.merge(
            calendario.drop(columns=["data_ref"]),
            on="janela_ts",
            how="left",
        )

        # Converte strings repetitivas para category (reduz RAM e disco)
        cols_cat = [
            "trecho_5km",
            "uf",
            "regional",
            "delegacia",
            "uop",
            "uso_solo",
            "tipo_pista",
            "tracado_via",
            "fase_dia_turno",
        ]
        for col in cols_cat:
            if col in grade.columns:
                grade[col] = grade[col].astype("category")

        linhas_uf = len(grade)
        positivos_uf = int(grade["tem_sinistro"].sum())
        total_linhas += linhas_uf
        total_positivos += positivos_uf

        caminho_uf = pasta_saida / f"uf={uf}"
        caminho_uf.mkdir(parents=True, exist_ok=True)
        grade.to_parquet(
            caminho_uf / "dados.parquet",
            engine="pyarrow",
            index=False,
            compression="snappy",
        )
        print(
            f"[UF={uf}] Trechos: {len(df_trechos_uf):,} | "
            f"Linhas: {linhas_uf:,} | Positivos: {positivos_uf:,} "
            f"({positivos_uf / linhas_uf * 100:.3f}%)"
        )

    print(
        f"\nMatriz concluida em: {pasta_saida.resolve()}\n"
        f"Total geral de linhas: {total_linhas:,} | "
        f"Total de janelas positivas: {total_positivos:,} "
        f"({total_positivos / total_linhas * 100:.3f}%)"
    )


def main() -> None:
    print("1/4 Carregando e discretizando sinistros...")
    df = carregar_e_discretizar(PASTA_ENTRADA)

    print("2/4 Construindo catalogo de trechos de 5 km...")
    trechos = construir_tabela_trechos(df)
    print(f"Total de trechos validos (min {MIN_SINISTROS_TRECHO} sinistro): {len(trechos):,}")

    print("3/4 Gerando calendario de turnos de 6h e flags temporais...")
    calendario = construir_calendario_turnos(DATA_INICIO, DATA_FIM)
    print(f"Total de janelas de 6h (2023-01-01 a 2026-10-31): {len(calendario):,}")

    print("4/4 Agregando alvos e gravando matriz particionada por UF...")
    alvos = agregar_alvos_por_janela(df)
    salvar_matriz_por_uf(trechos, calendario, alvos, PASTA_SAIDA)


if __name__ == "__main__":
    main()
