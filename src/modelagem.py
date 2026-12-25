import json
from pathlib import Path
import joblib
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
PASTA_MODELOS = Path("models")
ARQUIVO_MODELO_TXT = PASTA_MODELOS / "lgbm_risco_prf.txt"
ARQUIVO_MODELO_JOBLIB = PASTA_MODELOS / "lgbm_risco_prf.joblib"
ARQUIVO_METADADOS = PASTA_MODELOS / "metadados_modelo.json"
ARQUIVO_SNAPSHOT_TRECHOS = PASTA_MODELOS / "estado_atual_trechos.parquet"

ALPHA_SUAVIZACAO = 20.0
SEED = 42

FEATURES_NUMERICAS = [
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
    "eh_data_festiva",
    "eh_exodo_fim_ano",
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

TARGET = "tem_sinistro"


def adicionar_features_historicas(
    df: pd.DataFrame,
    alpha_suavizacao: float = ALPHA_SUAVIZACAO,
) -> tuple[pd.DataFrame, float]:
    """
    Cria features historicas por trecho e por (trecho, turno) sem vazamento de dados.
    Processa em ordem cronologica usando shift(1) antes de cumsum/rolling.
    """
    df = df.sort_values(["trecho_5km", "janela_ts"]).reset_index(drop=True)

    mask_treino = df["ano"] <= 2025
    prior_global = float(df.loc[mask_treino, TARGET].mean())

    grp_trecho = df.groupby("trecho_5km", observed=True)
    df["_sinistro_passado"] = grp_trecho[TARGET].shift(1)
    df["_score_passado"] = grp_trecho["score_log1p"].shift(1)

    soma_trecho = grp_trecho["_sinistro_passado"].cumsum().fillna(0.0)
    contagem_trecho = grp_trecho["_sinistro_passado"].cumcount()

    df["taxa_hist_trecho"] = (
        (soma_trecho + alpha_suavizacao * prior_global)
        / (contagem_trecho + alpha_suavizacao)
    ).astype("float32")

    grp_trecho_turno = df.groupby(["trecho_5km", "turno_6h"], observed=True)
    df["_sinistro_passado_tt"] = grp_trecho_turno[TARGET].shift(1)
    soma_tt = grp_trecho_turno["_sinistro_passado_tt"].cumsum().fillna(0.0)
    contagem_tt = grp_trecho_turno["_sinistro_passado_tt"].cumcount()

    df["taxa_hist_trecho_turno"] = (
        (soma_tt + alpha_suavizacao * prior_global)
        / (contagem_tt + alpha_suavizacao)
    ).astype("float32")

    # 7 dias = 28 turnos de 6h | 30 dias = 120 turnos de 6h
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

    df = df.drop(columns=["_sinistro_passado", "_score_passado", "_sinistro_passado_tt"])
    return df, prior_global


def carregar_e_preparar_dados(pasta: Path) -> tuple[pd.DataFrame, float]:
    if not pasta.exists():
        raise FileNotFoundError(f"Diretorio nao encontrado: {pasta.resolve()}")

    particoes = sorted(pasta.glob("uf=*/dados.parquet"))
    if not particoes:
        raise FileNotFoundError(f"Nenhuma particao parquet encontrada em {pasta.resolve()}")

    # Processa uma UF por vez para reduzir pico de RAM
    dfs_uf = []
    for arq in particoes:
        print(f"Carregando e calculando features historicas: {arq.parent.name}...")
        df_uf = pd.read_parquet(arq)
        df_uf, _ = adicionar_features_historicas(df_uf, alpha_suavizacao=ALPHA_SUAVIZACAO)
        dfs_uf.append(df_uf)

    df_total = pd.concat(dfs_uf, ignore_index=True)

    # Recalcula prior global exato no treino consolidado
    prior_global = float(df_total.loc[df_total["ano"] <= 2025, TARGET].mean())

    # Garante dtype category consistente nas categoricas apos o concat
    for col in FEATURES_CATEGORICAS:
        if col in df_total.columns:
            df_total[col] = df_total[col].astype("category")

    return df_total, prior_global


def salvar_snapshot_trechos(df: pd.DataFrame, caminho: Path) -> None:
    """
    Salva o ultimo estado historico conhecido de cada trecho_5km e turno_6h
    para ser usado diretamente na inferencia (OR-Tools / Streamlit).
    """
    colunas_base = [
        "trecho_5km",
        "uf",
        "br",
        "faixa_km_5",
        "latitude",
        "longitude",
        "regional",
        "delegacia",
        "uop",
        "uso_solo",
        "tipo_pista",
        "tracado_via",
        "turno_6h",
        "taxa_hist_trecho",
        "taxa_hist_trecho_turno",
        "sinistros_ult_7d",
        "mm_criticidade_7d",
        "sinistros_ult_30d",
        "mm_criticidade_30d",
        "janela_ts",
    ]
    colunas_base = [c for c in colunas_base if c in df.columns]

    snapshot = (
        df.sort_values("janela_ts")
        .groupby(["trecho_5km", "turno_6h"], observed=True, as_index=False)
        .last()[colunas_base]
    )
    snapshot.to_parquet(caminho, engine="pyarrow", index=False, compression="snappy")
    print(f"Snapshot para inferencia salvo em: {caminho.resolve()} ({len(snapshot):,} linhas)")


def avaliar_topk(y_true: np.ndarray, y_prob: np.ndarray, frac: float = 0.05) -> float:
    """Percentual de sinistros reais capturados no top X% de maior risco previsto."""
    k = max(1, int(len(y_prob) * frac))
    idx_top = np.argpartition(y_prob, -k)[-k:]
    total_pos = y_true.sum()
    if total_pos == 0:
        return 0.0
    return float(y_true[idx_top].sum() / total_pos * 100.0)


def main() -> None:
    PASTA_MODELOS.mkdir(parents=True, exist_ok=True)

    df, prior_global = carregar_e_preparar_dados(PASTA_MATRIZ)
    features = [c for c in FEATURES_NUMERICAS + FEATURES_CATEGORICAS if c in df.columns]
    cat_cols = [c for c in FEATURES_CATEGORICAS if c in features]

    # Split temporal estrito (com 1 mes de warm-up no inicio de 2023)
    mask_treino = (df["ano"] <= 2025) & (df["janela_ts"] >= "2023-02-01")
    mask_val = df["ano"] == 2026

    X_train = df.loc[mask_treino, features]
    y_train = df.loc[mask_treino, TARGET].to_numpy()

    X_val = df.loc[mask_val, features]
    y_val = df.loc[mask_val, TARGET].to_numpy()

    pos_train = int(y_train.sum())
    neg_train = len(y_train) - pos_train
    scale_pos_weight = neg_train / max(pos_train, 1)

    print("\n=== SPLIT TEMPORAL ===")
    print(f"Treino (Fev/2023 - Dez/2025): {len(X_train):,} linhas | Positivos: {pos_train:,} ({pos_train/len(X_train)*100:.3f}%)")
    print(f"Validacao (Jan - Out/2026):   {len(X_val):,} linhas | Positivos: {int(y_val.sum()):,} ({y_val.mean()*100:.3f}%)")
    print(f"Prior global (treino):        {prior_global:.6f}")
    print(f"scale_pos_weight calculado:   {scale_pos_weight:.2f}")

    # Configuracao LightGBM voltada para matriz esparsa e ranqueamento probabilistico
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
        scale_pos_weight=1.0,  # mantem probabilidades calibradas para o OR-Tools
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )

    modelo.fit(
        X_train,
        y_train,
        eval_X=X_val,
        eval_y=y_val,
        eval_metric="average_precision",
        categorical_feature=cat_cols,
        callbacks=[
            lgb.early_stopping(stopping_rounds=80, verbose=True),
            lgb.log_evaluation(period=100),
        ],
    )


    # Previsoes na validacao (Jan-Out 2026)
    y_prob = modelo.predict_proba(X_val)[:, 1]

    roc_auc = roc_auc_score(y_val, y_prob)
    pr_auc = average_precision_score(y_val, y_prob)
    logloss = log_loss(y_val, y_prob)
    brier = brier_score_loss(y_val, y_prob)
    captura_top5 = avaliar_topk(y_val, y_prob, frac=0.05)
    captura_top10 = avaliar_topk(y_val, y_prob, frac=0.10)

    print("\n=== METRICAS DE VALIDACAO (JAN - OUT 2026) ===")
    print(f"ROC-AUC:                {roc_auc:.4f}")
    print(f"PR-AUC (Avg Precision): {pr_auc:.4f} (baseline aleatorio = {y_val.mean():.4f})")
    print(f"Log Loss:               {logloss:.5f}")
    print(f"Brier Score:            {brier:.6f}")
    print(f"Captura no Top 5%:      {captura_top5:.2f}% dos sinistros reais")
    print(f"Captura no Top 10%:     {captura_top10:.2f}% dos sinistros reais")

    # Importancia de features por ganho
    imp = (
        pd.DataFrame(
            {
                "feature": features,
                "gain": modelo.booster_.feature_importance(importance_type="gain"),
            }
        )
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )
    print("\n=== TOP 15 FEATURES (IMPORTANCIA POR GAIN) ===")
    print(imp.head(15).to_string(index=False))

    # Salva modelo e artefatos
    modelo.booster_.save_model(str(ARQUIVO_MODELO_TXT))
    joblib.dump(modelo, ARQUIVO_MODELO_JOBLIB)

    metadados = {
        "features": features,
        "features_numericas": [c for c in FEATURES_NUMERICAS if c in features],
        "features_categoricas": cat_cols,
        "target": TARGET,
        "alpha_suavizacao": ALPHA_SUAVIZACAO,
        "prior_global_treino": round(prior_global, 8),
        "best_iteration": int(modelo.best_iteration_),
        "metricas_val_2026": {
            "roc_auc": round(float(roc_auc), 5),
            "pr_auc": round(float(pr_auc), 5),
            "baseline_pr_auc": round(float(y_val.mean()), 5),
            "log_loss": round(float(logloss), 6),
            "brier_score": round(float(brier), 7),
            "captura_top_5pct": round(captura_top5, 2),
            "captura_top_10pct": round(captura_top10, 2),
        },
    }
    with open(ARQUIVO_METADADOS, "w", encoding="utf-8") as f:
        json.dump(metadados, f, indent=2, ensure_ascii=False)

    salvar_snapshot_trechos(df, ARQUIVO_SNAPSHOT_TRECHOS)

    print(f"\nModelo salvo em:     {ARQUIVO_MODELO_TXT.resolve()}")
    print(f"Joblib salvo em:     {ARQUIVO_MODELO_JOBLIB.resolve()}")
    print(f"Metadados salvos em: {ARQUIVO_METADADOS.resolve()}")


if __name__ == "__main__":
    main()
