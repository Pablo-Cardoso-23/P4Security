import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

try:
    import holidays
except ImportError:
    holidays = None


ARQUIVO_MODELO = Path("models/lgbm_risco_prf.joblib")
ARQUIVO_METADADOS = Path("models/metadados_modelo.json")
ARQUIVO_SNAPSHOT = Path("models/estado_atual_trechos.parquet")

FATOR_TORTUOSIDADE = 1.25  # aproxima distancia rodoviaria a partir da Haversine
RAIO_TERRA_KM = 6371.0
VELOCIDADE_MEDIA_KMH = 80.0  # estimativa para converter km em minutos de resposta

MAPA_FASE_DIA = {
    0: "Plena Noite",
    1: "Pleno dia",
    2: "Pleno dia",
    3: "Anoitecer/Noite",
}


def matriz_haversine_km(
    lat_a: np.ndarray,
    lon_a: np.ndarray,
    lat_b: np.ndarray,
    lon_b: np.ndarray,
    fator_tortuosidade: float = FATOR_TORTUOSIDADE,
) -> np.ndarray:
    """
    Calcula matriz de distancias (len(a) x len(b)) em km usando Haversine
    com fator de tortuosidade para aproximar o trajeto viario.
    """
    lat1 = np.radians(lat_a)[:, None]
    lon1 = np.radians(lon_a)[:, None]
    lat2 = np.radians(lat_b)[None, :]
    lon2 = np.radians(lon_b)[None, :]

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return RAIO_TERRA_KM * c * fator_tortuosidade


def carregar_artefatos():
    if not ARQUIVO_MODELO.exists() or not ARQUIVO_METADADOS.exists() or not ARQUIVO_SNAPSHOT.exists():
        raise FileNotFoundError(
            "Artefatos ausentes em models/. Execute src/modelagem.py primeiro."
        )
    modelo = joblib.load(ARQUIVO_MODELO)
    with open(ARQUIVO_METADADOS, "r", encoding="utf-8") as f:
        metadados = json.load(f)
    snapshot = pd.read_parquet(ARQUIVO_SNAPSHOT)
    return modelo, metadados, snapshot


def prever_risco_cenario(
    snapshot: pd.DataFrame,
    modelo,
    metadados: dict,
    uf: str,
    data_cenario: pd.Timestamp,
    turno_6h: int,
) -> pd.DataFrame:
    """
    Gera a probabilidade prevista de sinistro para todos os trechos de 5 km
    da UF selecionada em uma data e turno especificos.
    """
    df = snapshot[(snapshot["uf"] == uf) & (snapshot["turno_6h"] == turno_6h)].copy()
    if df.empty:
        raise ValueError(f"Nenhum trecho encontrado para UF={uf} e turno_6h={turno_6h}.")

    df = df.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)

    ano = int(data_cenario.year)
    mes = int(data_cenario.month)
    dia = int(data_cenario.day)
    dia_semana_num = int(data_cenario.weekday())
    semana_ano = int(data_cenario.isocalendar().week)

    if holidays is not None:
        feriados_set = set(holidays.Brazil(years=[ano, ano + 1]).keys())
        eh_feriado = int(data_cenario.date() in feriados_set)
        eh_vespera = int(
            ((data_cenario + pd.Timedelta(days=1)).date() in feriados_set) and (eh_feriado == 0)
        )
    else:
        eh_feriado = 0
        eh_vespera = 0

    mes_dia = data_cenario.strftime("%m-%d")
    eh_data_festiva = int(mes_dia in {"12-24", "12-25", "12-31", "01-01"})
    eh_exodo = int(
        (mes == 12 and 18 <= dia <= 23) or (mes == 12 and 27 <= dia <= 29)
    )
    eh_alta_temporada = int(mes in {1, 7, 12})

    df["mes"] = np.int8(mes)
    df["dia"] = np.int8(dia)
    df["dia_semana_num"] = np.int8(dia_semana_num)
    df["semana_ano"] = np.int8(semana_ano)
    df["eh_fim_de_semana"] = np.int8(dia_semana_num >= 5)
    df["eh_feriado"] = np.int8(eh_feriado)
    df["eh_vespera_feriado"] = np.int8(eh_vespera)
    df["eh_data_festiva"] = np.int8(eh_data_festiva)
    df["eh_exodo_fim_ano"] = np.int8(eh_exodo)
    df["eh_alta_temporada"] = np.int8(eh_alta_temporada)
    df["fase_dia_turno"] = MAPA_FASE_DIA[turno_6h]

    cat_cols = metadados["features_categoricas"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype("category")

    features = metadados["features"]
    df["prob_risco"] = modelo.predict_proba(df[features])[:, 1].astype("float64")
    return df.sort_values("prob_risco", ascending=False).reset_index(drop=True)


def construir_candidatos(df_risco: pd.DataFrame, modo: str = "uop", max_candidatos: int = 200) -> pd.DataFrame:
    """
    Define os pontos candidatos onde as viaturas podem se posicionar:
    - 'uop': centroide operacional de cada UOP (mais realista para baseamento PRF)
    - 'trechos': top trechos de 5 km de maior risco (patrulhamento avancado)
    """
    if modo == "uop" and "uop" in df_risco.columns:
        cand = (
            df_risco.groupby("uop", observed=True, as_index=False)
            .agg(
                latitude=("latitude", "mean"),
                longitude=("longitude", "mean"),
                br=("br", "first"),
                delegacia=("delegacia", "first"),
            )
            .rename(columns={"uop": "id_base"})
        )
        cand["tipo_base"] = "UOP"
        return cand.reset_index(drop=True)

    cand = (
        df_risco.sort_values("prob_risco", ascending=False)
        .head(max_candidatos)[["trecho_5km", "latitude", "longitude", "br", "delegacia"]]
        .rename(columns={"trecho_5km": "id_base"})
        .reset_index(drop=True)
    )
    cand["tipo_base"] = "Trecho 5km"
    return cand


def otimizar_alocacao_viaturas(
    df_risco: pd.DataFrame,
    n_viaturas: int,
    modo_bases: str = "uop",
    max_trechos_demanda: int = 250,
    max_candidatos: int = 200,
    tempo_limite_seg: int = 20,
) -> dict:
    """
    Resolve o problema de p-medianas ponderado pelo risco previsto usando
    scipy.optimize.milp (solver HiGHS).

    Quando n_viaturas > len(candidatos), todas as bases candidatas sao abertas
    e as viaturas excedentes sao distribuidas como reforco proporcional ao
    risco_acumulado (coluna viaturas_alocadas em df_bases).
    """
    demanda = (
        df_risco.sort_values("prob_risco", ascending=False)
        .head(max_trechos_demanda)
        .reset_index(drop=True)
    )
    limite_cand = max(int(max_candidatos), min(int(n_viaturas), len(demanda)))
    candidatos = construir_candidatos(demanda, modo=modo_bases, max_candidatos=limite_cand)

    n_viaturas_solicitadas = max(1, int(n_viaturas))
    num_d = len(demanda)
    num_c = len(candidatos)
    n_bases_abrir = min(n_viaturas_solicitadas, num_c)

    dist_km = matriz_haversine_km(
        demanda["latitude"].to_numpy(),
        demanda["longitude"].to_numpy(),
        candidatos["latitude"].to_numpy(),
        candidatos["longitude"].to_numpy(),
    )
    pesos = demanda["prob_risco"].to_numpy()

    if n_viaturas_solicitadas >= num_c:
        # Todas as bases candidatas sao abertas; cada trecho vai para a base mais proxima
        status_solver = "OPTIMAL"
        bases_selecionadas_idx = list(range(num_c))
        idx_atribuido = np.argmin(dist_km, axis=1)
    else:
        num_x = num_d * num_c
        n_vars = num_c + num_x

        # Funcao objetivo: 0 para y_j, w_i * dist_{i,j} para x_{i,j}
        c = np.zeros(n_vars, dtype="float64")
        c[num_c:] = (pesos[:, None] * dist_km).ravel()

        # Construcao vetorizada das restricoes em formato esparso (CSC)
        # Bloco 1: sum_j y_j == n_bases_abrir (1 linha)
        row_b1 = np.zeros(num_c, dtype=int)
        col_b1 = np.arange(num_c, dtype=int)
        val_b1 = np.ones(num_c, dtype="float64")

        # Bloco 2: sum_j x_{i,j} == 1 (num_d linhas)
        row_b2 = 1 + np.repeat(np.arange(num_d, dtype=int), num_c)
        col_b2 = num_c + np.arange(num_x, dtype=int)
        val_b2 = np.ones(num_x, dtype="float64")

        # Bloco 3: x_{i,j} - y_j <= 0 (num_d * num_c linhas)
        idx_b3 = np.arange(num_x, dtype=int)
        row_b3_base = 1 + num_d + idx_b3
        row_b3 = np.concatenate([row_b3_base, row_b3_base])
        col_b3 = np.concatenate([num_c + idx_b3, np.tile(np.arange(num_c, dtype=int), num_d)])
        val_b3 = np.concatenate([np.ones(num_x, dtype="float64"), -np.ones(num_x, dtype="float64")])

        rows = np.concatenate([row_b1, row_b2, row_b3])
        cols = np.concatenate([col_b1, col_b2, col_b3])
        vals = np.concatenate([val_b1, val_b2, val_b3])

        n_restricoes = 1 + num_d + num_x
        matriz_a = csc_matrix((vals, (rows, cols)), shape=(n_restricoes, n_vars))

        lb = np.concatenate([
            np.array([float(n_bases_abrir)]),
            np.ones(num_d, dtype="float64"),
            np.full(num_x, -np.inf, dtype="float64"),
        ])
        ub = np.concatenate([
            np.array([float(n_bases_abrir)]),
            np.ones(num_d, dtype="float64"),
            np.zeros(num_x, dtype="float64"),
        ])

        restricoes = LinearConstraint(matriz_a, lb, ub)
        integrality = np.ones(n_vars, dtype="int8")  # todas as variaveis sao binarias
        limites = Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars))

        res = milp(
            c=c,
            integrality=integrality,
            bounds=limites,
            constraints=restricoes,
            options={"time_limit": float(tempo_limite_seg)},
        )

        if res.x is None or res.status not in (0, 1):
            raise RuntimeError(
                f"Solver HiGHS nao encontrou solucao viavel (status={res.status}, msg={res.message})."
            )

        status_solver = "OPTIMAL" if res.status == 0 else "FEASIBLE"
        y_sol = res.x[:num_c]
        x_sol = res.x[num_c:].reshape((num_d, num_c))

        bases_selecionadas_idx = [j for j in range(num_c) if y_sol[j] > 0.5]
        idx_atribuido = np.argmax(x_sol, axis=1)

    atribuicoes = []
    for i in range(num_d):
        j = int(idx_atribuido[i])
        d = float(dist_km[i, j])
        atribuicoes.append(
            {
                "trecho_5km": demanda.loc[i, "trecho_5km"],
                "br": int(demanda.loc[i, "br"]),
                "faixa_km_5": int(demanda.loc[i, "faixa_km_5"]),
                "lat_trecho": float(demanda.loc[i, "latitude"]),
                "lon_trecho": float(demanda.loc[i, "longitude"]),
                "prob_risco": float(pesos[i]),
                "id_base": str(candidatos.loc[j, "id_base"]),
                "lat_base": float(candidatos.loc[j, "latitude"]),
                "lon_base": float(candidatos.loc[j, "longitude"]),
                "dist_km": d,
                "tempo_est_min": d / VELOCIDADE_MEDIA_KMH * 60.0,
            }
        )

    df_atrib = pd.DataFrame(atribuicoes)
    df_bases = candidatos.iloc[bases_selecionadas_idx].copy().reset_index(drop=True)

    resumo_base = (
        df_atrib.groupby("id_base", as_index=False)
        .agg(
            trechos_cobertos=("trecho_5km", "count"),
            risco_acumulado=("prob_risco", "sum"),
            dist_media_km=("dist_km", "mean"),
            dist_max_km=("dist_km", "max"),
        )
    )
    df_bases = df_bases.merge(resumo_base, on="id_base", how="left")
    df_bases["trechos_cobertos"] = df_bases["trechos_cobertos"].fillna(0).astype(int)
    df_bases["risco_acumulado"] = df_bases["risco_acumulado"].fillna(0.0).astype("float64")
    df_bases["dist_media_km"] = df_bases["dist_media_km"].fillna(0.0).astype("float64")
    df_bases["dist_max_km"] = df_bases["dist_max_km"].fillna(0.0).astype("float64")

    # Aloca 1 viatura por base aberta + reforco proporcional ao risco_acumulado
    df_bases = df_bases.sort_values("risco_acumulado", ascending=False).reset_index(drop=True)
    df_bases["viaturas_alocadas"] = 1
    df_bases["viaturas_alocadas"] = df_bases["viaturas_alocadas"].astype(int)

    excedente = max(0, n_viaturas_solicitadas - len(df_bases))
    if excedente > 0 and len(df_bases) > 0:
        pesos_risco = df_bases["risco_acumulado"].to_numpy(dtype="float64")
        soma_risco = float(pesos_risco.sum())
        if soma_risco > 0.0:
            quotas = (pesos_risco / soma_risco) * excedente
            adicional = np.floor(quotas).astype(int)
            restante = int(excedente - adicional.sum())
            if restante > 0:
                residuos = quotas - adicional
                ordem_resto = np.argsort(-residuos, kind="stable")[:restante]
                adicional[ordem_resto] += 1
            df_bases["viaturas_alocadas"] = (
                df_bases["viaturas_alocadas"].to_numpy(dtype=int) + adicional
            )

    dist_ponderada_media = float(
        (df_atrib["dist_km"] * df_atrib["prob_risco"]).sum() / max(df_atrib["prob_risco"].sum(), 1e-9)
    )

    return {
        "status": status_solver,
        "df_bases": df_bases,
        "df_atribuicoes": df_atrib,
        "dist_ponderada_media_km": round(dist_ponderada_media, 2),
        "tempo_medio_resposta_min": round(dist_ponderada_media / VELOCIDADE_MEDIA_KMH * 60.0, 1),
        "n_viaturas_solicitadas": n_viaturas_solicitadas,
        "n_bases_candidatas": num_c,
    }


def calcular_baseline_fixo(
    df_risco: pd.DataFrame,
    n_viaturas: int,
    modo_bases: str = "uop",
    max_trechos_demanda: int = 250,
    max_candidatos: int = 200,
) -> dict:
    """
    Calcula um baseline simples (sem otimizacao de distancia), posicionando as
    N viaturas nos pontos com maior historico de sinistros (taxa_hist_trecho)
    e atribuindo cada trecho de demanda a base fixa mais proxima.
    """
    demanda = (
        df_risco.sort_values("prob_risco", ascending=False)
        .head(max_trechos_demanda)
        .reset_index(drop=True)
    )
    limite_cand = max(int(max_candidatos), min(int(n_viaturas), len(demanda)))
    candidatos = construir_candidatos(demanda, modo=modo_bases, max_candidatos=limite_cand)
    n_bases_abrir = min(max(1, int(n_viaturas)), len(candidatos))

    col_hist = "taxa_hist_trecho" if "taxa_hist_trecho" in demanda.columns else "prob_risco"
    if modo_bases == "uop" and "uop" in demanda.columns:
        ranking = (
            demanda.groupby("uop", observed=True)[col_hist]
            .sum()
            .reset_index()
            .rename(columns={"uop": "id_base", col_hist: "score_hist"})
        )
    else:
        ranking = (
            demanda[["trecho_5km", col_hist]]
            .rename(columns={"trecho_5km": "id_base", col_hist: "score_hist"})
        )

    candidatos = candidatos.merge(ranking, on="id_base", how="left")
    candidatos["score_hist"] = candidatos["score_hist"].fillna(0.0)

    df_bases = (
        candidatos.sort_values("score_hist", ascending=False)
        .head(n_bases_abrir)
        .drop(columns=["score_hist"])
        .reset_index(drop=True)
    )

    dist_km = matriz_haversine_km(
        demanda["latitude"].to_numpy(),
        demanda["longitude"].to_numpy(),
        df_bases["latitude"].to_numpy(),
        df_bases["longitude"].to_numpy(),
    )

    idx_mais_proxima = np.argmin(dist_km, axis=1)
    pesos = demanda["prob_risco"].to_numpy()
    dist_min = dist_km[np.arange(len(demanda)), idx_mais_proxima]

    dist_ponderada_media = float(
        (dist_min * pesos).sum() / max(pesos.sum(), 1e-9)
    )

    return {
        "df_bases": df_bases,
        "dist_ponderada_media_km": round(dist_ponderada_media, 2),
        "tempo_medio_resposta_min": round(dist_ponderada_media / VELOCIDADE_MEDIA_KMH * 60.0, 1),
        "bases_selecionadas": df_bases["id_base"].astype(str).tolist(),
    }



def main() -> None:
    modelo, metadados, snapshot = carregar_artefatos()

    uf_teste = "DF"
    data_teste = pd.Timestamp("2025-12-26")
    turno_teste = 3
    n_viaturas = 4

    print(
        f"Simulando cenario: UF={uf_teste} | Data={data_teste.strftime('%Y-%m-%d')} | "
        f"Turno={turno_teste} ({MAPA_FASE_DIA[turno_teste]}) | Viaturas={n_viaturas}"
    )

    df_risco = prever_risco_cenario(snapshot, modelo, metadados, uf_teste, data_teste, turno_teste)
    resultado = otimizar_alocacao_viaturas(
        df_risco=df_risco,
        n_viaturas=n_viaturas,
        modo_bases="uop",
    )

    print(f"\nStatus do solver (HiGHS):       {resultado['status']}")
    print(f"Distancia media ponderada (km): {resultado['dist_ponderada_media_km']:.2f} km")
    print(f"Tempo medio estimado (80 km/h): {resultado['tempo_medio_resposta_min']:.1f} min")

    print("\n=== ALOCACAO OTIMA DE VIATURAS ===")
    cols_exibir = ["id_base", "tipo_base", "br", "trechos_cobertos", "risco_acumulado", "dist_media_km", "dist_max_km"]
    df_show = resultado["df_bases"][cols_exibir].copy()
    df_show["risco_acumulado"] = df_show["risco_acumulado"].round(4)
    df_show["dist_media_km"] = df_show["dist_media_km"].round(2)
    df_show["dist_max_km"] = df_show["dist_max_km"].round(2)
    print(df_show.to_string(index=False))

    saida = Path("relatorios/alocacao_exemplo.csv")
    saida.parent.mkdir(parents=True, exist_ok=True)
    resultado["df_atribuicoes"].to_csv(saida, index=False)
    print(f"\nAtribuicoes salvas em: {saida.resolve()}")


if __name__ == "__main__":
    main()
