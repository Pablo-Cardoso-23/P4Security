import numpy as np
import pandas as pd


def adicionar_features_historicas(df: pd.DataFrame, alpha_suavizacao: float = 20.0) -> pd.DataFrame:
    """
    Cria features historicas por trecho e por (trecho, turno) sem vazamento de dados.
    Processa os dados em ordem cronologica usando shift(1) antes de expanding/rolling.
    """
    # 1. Ordenacao cronologica obrigatoria
    df = df.sort_values(["trecho_5km", "janela_ts"]).reset_index(drop=True)

    # Prior global leve calculado apenas sobre o treino (2023-2025) para evitar ruido no inicio
    mask_treino = df["ano"] <= 2025
    prior_global = float(df.loc[mask_treino, "tem_sinistro"].mean())

    # ------------------------------------------------------------------
    # A. Taxa historica acumulada por trecho (todo o passado ate t-1)
    # ------------------------------------------------------------------
    grp_trecho = df.groupby("trecho_5km", observed=True)

    df["_sinistro_passado"] = grp_trecho["tem_sinistro"].shift(1)
    df["_score_passado"] = grp_trecho["score_log1p"].shift(1)

    soma_trecho = grp_trecho["_sinistro_passado"].cumsum().fillna(0.0)
    contagem_trecho = grp_trecho["_sinistro_passado"].cumcount()  # t=0 tem 0 observacoes passadas

    # Taxa suavizada (Bayesiana): evita que 1 sinistro nos primeiros dias vire risco = 100%
    df["taxa_hist_trecho"] = (
        (soma_trecho + alpha_suavizacao * prior_global)
        / (contagem_trecho + alpha_suavizacao)
    ).astype("float32")

    # ------------------------------------------------------------------
    # B. Taxa historica acumulada por (trecho_5km, turno_6h)
    # ------------------------------------------------------------------
    grp_trecho_turno = df.groupby(["trecho_5km", "turno_6h"], observed=True)

    df["_sinistro_passado_tt"] = grp_trecho_turno["tem_sinistro"].shift(1)
    soma_tt = grp_trecho_turno["_sinistro_passado_tt"].cumsum().fillna(0.0)
    contagem_tt = grp_trecho_turno["_sinistro_passado_tt"].cumcount()

    df["taxa_hist_trecho_turno"] = (
        (soma_tt + alpha_suavizacao * prior_global)
        / (contagem_tt + alpha_suavizacao)
    ).astype("float32")

    # ------------------------------------------------------------------
    # C. Medias e somas moveis recentes (7 dias = 28 turnos | 30 dias = 120 turnos)
    # ------------------------------------------------------------------
    for dias, janelas in [(7, 28), (30, 120)]:
        df[f"sinistros_ult_{dias}d"] = (
            grp_trecho["_sinistro_passado"]
            .rolling(window=janelas, min_periods=1)
            .sum()
            .reset_index(level=0, drop=True)
            .fillna(0.0)
            .astype("float32")
        )

        df[f"mm_criticidade_{dias}d"] = (
            grp_trecho["_score_passado"]
            .rolling(window=janelas, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .fillna(0.0)
            .astype("float32")
        )

    # Remove colunas auxiliares
    df = df.drop(columns=["_sinistro_passado", "_score_passado", "_sinistro_passado_tt"])

    return df
