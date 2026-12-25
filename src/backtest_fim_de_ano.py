from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


PASTA_MATRIZ = Path("dados_tratados/matriz_features_5km_6h")
ALPHA_SUAVIZACAO = 20.0
SEED = 42
TARGET = "tem_sinistro"

FLAGS_FIM_DE_ANO = ["eh_data_festiva", "eh_exodo_fim_ano"]

FEATURES_NUMERICAS_BASE = [
    "br",
    "faixa_km_5",
    "mes",
    "dia",
    "dia_semana_num",
    "semana_ano",
    "turno_6h",
    "eh_fim_de_semana",
    "eh_feriado",
    "eh_vespera_feriado",
    "eh_alta_temporada",
    "taxa_hist_trecho",
    "taxa_hist_trecho_turno",
    "sinistros_ult_7d",
    "mm_criticidade_7d",
    "sinistros_ult_30d",
    "mm_criticidade_30d",
]

FEATURES_CATEGORICAS = [
    "uf",
    "regional",
    "delegacia",
    "uop",
    "uso_solo",
    "tipo_pista",
    "tracado_via",
    "fase_dia_turno",
]


def adicionar_features_historicas(
    df: pd.DataFrame,
    prior_global: float,
    alpha_suavizacao: float = ALPHA_SUAVIZACAO,
) -> pd.DataFrame:
    df = df.sort_values(["trecho_5km", "janela_ts"]).reset_index(drop=True)

    grp_trecho = df.groupby("trecho_5km", observed=True)
    df["_sinistro_passado"] = grp_trecho[TARGET].shift(1)
    df["_score_passado"] = grp_trecho["score_log1p"].shift(1)

    soma_trecho = grp_trecho["_sinistro_passado"].cumsum().fillna(0.0)
    contagem_trecho = grp_trecho["_sinistro_passado"].cumcount()
    df["taxa_hist_trecho"] = (
        (soma_trecho + alpha_suavizacao * prior_global)
        / (contagem_trecho + alpha_suavizacao)
    ).astype("float32")

    grp_tt = df.groupby(["trecho_5km", "turno_6h"], observed=True)
    df["_sinistro_passado_tt"] = grp_tt[TARGET].shift(1)
    soma_tt = grp_tt["_sinistro_passado_tt"].cumsum().fillna(0.0)
    contagem_tt = grp_tt["_sinistro_passado_tt"].cumcount()
    df["taxa_hist_trecho_turno"] = (
        (soma_tt + alpha_suavizacao * prior_global)
        / (contagem_tt + alpha_suavizacao)
    ).astype("float32")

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

    return df.drop(columns=["_sinistro_passado", "_score_passado", "_sinistro_passado_tt"])


def carregar_dados_backtest(pasta: Path) -> pd.DataFrame:
    particoes = sorted(pasta.glob("uf=*/dados.parquet"))
    if not particoes:
        raise FileNotFoundError(f"Nenhuma particao parquet encontrada em {pasta.resolve()}")

    # Calcula o prior_global apenas sobre 2023-2024 para evitar vazamento
    soma_pos = 0
    total_linhas = 0
    for arq in particoes:
        df_tmp = pd.read_parquet(arq, columns=["ano", TARGET])
        mask = df_tmp["ano"].isin([2023, 2024])
        soma_pos += int(df_tmp.loc[mask, TARGET].sum())
        total_linhas += int(mask.sum())

    prior_global = soma_pos / max(total_linhas, 1)
    print(f"Prior global (2023-2024): {prior_global:.6f}")

    dfs_uf = []
    for arq in particoes:
        print(f"Processando {arq.parent.name}...")
        df_uf = pd.read_parquet(arq)
        # Mantem apenas ate o fim de 2025 para acelerar o backtest
        df_uf = df_uf[df_uf["ano"] <= 2025].copy()
        df_uf = adicionar_features_historicas(df_uf, prior_global=prior_global)
        dfs_uf.append(df_uf)

    df_total = pd.concat(dfs_uf, ignore_index=True)
    for col in FEATURES_CATEGORICAS:
        if col in df_total.columns:
            df_total[col] = df_total[col].astype("category")

    return df_total


def treinar_e_avaliar(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    features: list[str],
    cat_cols: list[str],
    nome_modelo: str,
) -> tuple[dict, np.ndarray]:
    X_train = df_train[features]
    y_train = df_train[TARGET].to_numpy()
    X_val = df_val[features]
    y_val = df_val[TARGET].to_numpy()

    modelo = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1200,
        learning_rate=0.03,
        num_leaves=63,
        max_depth=8,
        min_child_samples=150,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        scale_pos_weight=1.0,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )

    print(f"\nTreinando [{nome_modelo}] ({len(features)} features)...")
    modelo.fit(
        X_train,
        y_train,
        eval_X=X_val,
        eval_y=y_val,
        eval_metric="average_precision",
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
    )

    y_prob = modelo.predict_proba(X_val)[:, 1]
    metricas = {
        "modelo": nome_modelo,
        "best_iter": int(modelo.best_iteration_),
        "roc_auc": roc_auc_score(y_val, y_prob),
        "pr_auc": average_precision_score(y_val, y_prob),
        "log_loss": log_loss(y_val, y_prob),
        "brier": brier_score_loss(y_val, y_prob),
    }

    return metricas, y_prob


def imprimir_calibracao_recortes(
    df_val: pd.DataFrame,
    prob_sem: np.ndarray,
    prob_com: np.ndarray,
) -> None:
    aux = pd.DataFrame(
        {
            "y_true": df_val[TARGET].to_numpy(),
            "prob_sem": prob_sem,
            "prob_com": prob_com,
            "eh_data_festiva": df_val["eh_data_festiva"].to_numpy(),
            "eh_exodo_fim_ano": df_val["eh_exodo_fim_ano"].to_numpy(),
            "mes": df_val["mes"].to_numpy(),
        }
    )

    recortes = [
        ("Nov/2025 (todos os dias)", aux["mes"] == 11),
        ("Dez/2025 (dias comuns)", (aux["mes"] == 12) & (aux["eh_exodo_fim_ano"] == 0) & (aux["eh_data_festiva"] == 0)),
        ("Dez/2025 (eh_exodo_fim_ano)", aux["eh_exodo_fim_ano"] == 1),
        ("Dez/2025 (eh_data_festiva)", aux["eh_data_festiva"] == 1),
    ]

    print("\n=== CALIBRACAO POR RECORTE (PROB. MEDIA PREVISTA vs TAXA REAL) ===")
    linhas = []
    for nome, mask in recortes:
        sub = aux[mask]
        if sub.empty:
            continue
        taxa_real = sub["y_true"].mean() * 100
        prev_sem = sub["prob_sem"].mean() * 100
        prev_com = sub["prob_com"].mean() * 100
        linhas.append(
            {
                "recorte": nome,
                "janelas": len(sub),
                "sinistros": int(sub["y_true"].sum()),
                "taxa_real_%": round(taxa_real, 3),
                "prev_sem_%": round(prev_sem, 3),
                "prev_com_%": round(prev_com, 3),
                "erro_abs_sem": round(abs(prev_sem - taxa_real), 4),
                "erro_abs_com": round(abs(prev_com - taxa_real), 4),
            }
        )

    print(pd.DataFrame(linhas).to_string(index=False))


def main() -> None:
    df = carregar_dados_backtest(PASTA_MATRIZ)

    # Treino: Fev/2023 a Dez/2024 | Teste: Nov e Dez/2025
    mask_train = (df["ano"].isin([2023, 2024])) & (df["janela_ts"] >= "2023-02-01")
    mask_val = (df["ano"] == 2025) & (df["mes"].isin([11, 12]))

    df_train = df.loc[mask_train].copy()
    df_val = df.loc[mask_val].copy()

    print("\n=== SPLIT DO BACKTEST ===")
    print(
        f"Treino (Fev/2023 - Dez/2024): {len(df_train):,} linhas | "
        f"Positivos: {int(df_train[TARGET].sum()):,} ({df_train[TARGET].mean()*100:.3f}%)"
    )
    print(
        f"Teste  (Nov - Dez/2025):      {len(df_val):,} linhas | "
        f"Positivos: {int(df_val[TARGET].sum()):,} ({df_val[TARGET].mean()*100:.3f}%)"
    )

    features_sem = [
        c for c in FEATURES_NUMERICAS_BASE + FEATURES_CATEGORICAS if c in df.columns
    ]
    features_com = [
        c
        for c in FEATURES_NUMERICAS_BASE + FLAGS_FIM_DE_ANO + FEATURES_CATEGORICAS
        if c in df.columns
    ]
    cat_cols = [c for c in FEATURES_CATEGORICAS if c in features_com]

    res_sem, prob_sem = treinar_e_avaliar(
        df_train, df_val, features_sem, cat_cols, "SEM_FLAGS_FIM_DE_ANO"
    )
    res_com, prob_com = treinar_e_avaliar(
        df_train, df_val, features_com, cat_cols, "COM_FLAGS_FIM_DE_ANO"
    )

    print("\n=== COMPARACAO GLOBAL (NOV - DEZ 2025) ===")
    comp = pd.DataFrame([res_sem, res_com])
    print(comp.round(5).to_string(index=False))

    imprimir_calibracao_recortes(df_val, prob_sem, prob_com)


if __name__ == "__main__":
    main()
