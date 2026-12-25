import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


PASTA_MATRIZ = Path("dados_tratados/matriz_features_5km_6h")
ARQUIVO_MODELO = Path("models/lgbm_risco_prf.joblib")
ARQUIVO_METADADOS = Path("models/metadados_modelo.json")
PASTA_SAIDA = Path("relatorios/avaliacao_modelo")

MAX_PONTOS_CURVA = 2000


def adicionar_features_historicas(
    df: pd.DataFrame,
    prior_global: float,
    alpha_suavizacao: float,
    target: str,
) -> pd.DataFrame:
    df = df.sort_values(["trecho_5km", "janela_ts"]).reset_index(drop=True)

    grp_trecho = df.groupby("trecho_5km", observed=True)
    df["_sinistro_passado"] = grp_trecho[target].shift(1)
    df["_score_passado"] = grp_trecho["score_log1p"].shift(1)

    soma_trecho = grp_trecho["_sinistro_passado"].cumsum().fillna(0.0)
    contagem_trecho = grp_trecho["_sinistro_passado"].cumcount()
    df["taxa_hist_trecho"] = (
        (soma_trecho + alpha_suavizacao * prior_global)
        / (contagem_trecho + alpha_suavizacao)
    ).astype("float32")

    grp_tt = df.groupby(["trecho_5km", "turno_6h"], observed=True)
    df["_sinistro_passado_tt"] = grp_tt[target].shift(1)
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


def carregar_validacao_2026(meta: dict) -> tuple[pd.DataFrame, np.ndarray]:
    particoes = sorted(PASTA_MATRIZ.glob("uf=*/dados.parquet"))
    if not particoes:
        raise FileNotFoundError(f"Nenhuma particao encontrada em {PASTA_MATRIZ.resolve()}")

    prior_global = float(meta["prior_global_treino"])
    alpha = float(meta["alpha_suavizacao"])
    target = meta["target"]
    features = meta["features"]
    cat_cols = meta["features_categoricas"]

    dfs_val = []
    for arq in particoes:
        print(f"Carregando {arq.parent.name}...")
        df_uf = pd.read_parquet(arq)
        df_uf = adicionar_features_historicas(df_uf, prior_global, alpha, target)
        dfs_val.append(df_uf[df_uf["ano"] == 2026].copy())

    df_val = pd.concat(dfs_val, ignore_index=True)
    for col in cat_cols:
        if col in df_val.columns:
            df_val[col] = df_val[col].astype("category")

    return df_val[features], df_val[target].to_numpy()


def amostrar_indices(tamanho: int, max_pontos: int = MAX_PONTOS_CURVA) -> np.ndarray:
    if tamanho <= max_pontos:
        return np.arange(tamanho)
    return np.unique(np.linspace(0, tamanho - 1, max_pontos, dtype=int))


def gerar_curva_pr(y_true: np.ndarray, y_prob: np.ndarray, pasta: Path) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    baseline = float(y_true.mean())

    idx = amostrar_indices(len(recall))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recall[idx],
            y=precision[idx],
            mode="lines",
            name=f"LightGBM (PR-AUC = {pr_auc:.4f})",
            line=dict(color="#1f77b4", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[baseline, baseline],
            mode="lines",
            name=f"Baseline aleatorio ({baseline:.4f})",
            line=dict(color="#7f7f7f", width=1.5, dash="dash"),
        )
    )
    fig.update_layout(
        title="Curva Precision-Recall (Validacao Jan-Out 2026)",
        xaxis_title="Recall (Sinistros Capturados)",
        yaxis_title="Precision",
        template="plotly_white",
        legend=dict(x=0.62, y=0.95),
    )
    fig.write_html(pasta / "01_curva_precision_recall.html")


def gerar_curva_roc(y_true: np.ndarray, y_prob: np.ndarray, pasta: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)

    idx = amostrar_indices(len(fpr))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr[idx],
            y=tpr[idx],
            mode="lines",
            name=f"LightGBM (ROC-AUC = {roc_auc:.4f})",
            line=dict(color="#0b559f", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Aleatorio (ROC-AUC = 0.5000)",
            line=dict(color="#7f7f7f", width=1.5, dash="dash"),
        )
    )
    fig.update_layout(
        title="Curva ROC (Validacao Jan-Out 2026)",
        xaxis_title="Taxa de Falsos Positivos (FPR)",
        yaxis_title="Taxa de Verdadeiros Positivos (TPR / Recall)",
        template="plotly_white",
        legend=dict(x=0.58, y=0.08),
    )
    fig.write_html(pasta / "02_curva_roc.html")


def gerar_captura_topk(y_true: np.ndarray, y_prob: np.ndarray, pasta: Path) -> None:
    # Ordena janelas da maior probabilidade prevista para a menor
    ordem = np.argsort(-y_prob)
    y_ord = y_true[ordem]
    total_pos = y_ord.sum()
    n = len(y_ord)

    # Avalia percentuais de 1% a 100%
    percentuais = np.arange(1, 101)
    indices_corte = np.maximum(1, (n * percentuais / 100.0).astype(int))
    soma_acum = np.cumsum(y_ord)
    captura_pct = soma_acum[indices_corte - 1] / total_pos * 100.0

    cap_5 = float(captura_pct[4])
    cap_10 = float(captura_pct[9])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=percentuais,
            y=captura_pct,
            mode="lines",
            name="LightGBM (ganho acumulado)",
            line=dict(color="#1f77b4", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 100],
            y=[0, 100],
            mode="lines",
            name="Selecao aleatoria",
            line=dict(color="#7f7f7f", width=1.5, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[5, 10],
            y=[cap_5, cap_10],
            mode="markers+text",
            name="Pontos operacionais (Top 5% e 10%)",
            text=[f"Top 5%: {cap_5:.1f}%", f"Top 10%: {cap_10:.1f}%"],
            textposition="top right",
            marker=dict(color="#d62728", size=9),
        )
    )
    fig.update_layout(
        title="Curva de Captura Top-K (Validacao Jan-Out 2026)",
        xaxis_title="Percentual de janelas (trecho x turno) priorizadas (%)",
        yaxis_title="Percentual de sinistros reais capturados (%)",
        template="plotly_white",
        legend=dict(x=0.55, y=0.12),
    )
    fig.write_html(pasta / "03_captura_topk.html")


def main() -> None:
    if not ARQUIVO_MODELO.exists() or not ARQUIVO_METADADOS.exists():
        raise FileNotFoundError("Modelo ou metadados nao encontrados em models/.")

    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

    with open(ARQUIVO_METADADOS, "r", encoding="utf-8") as f:
        meta = json.load(f)

    modelo = joblib.load(ARQUIVO_MODELO)
    X_val, y_val = carregar_validacao_2026(meta)

    print("Gerando previsoes em Jan-Out 2026...")
    y_prob = modelo.predict_proba(X_val)[:, 1]

    gerar_curva_pr(y_val, y_prob, PASTA_SAIDA)
    gerar_curva_roc(y_val, y_prob, PASTA_SAIDA)
    gerar_captura_topk(y_val, y_prob, PASTA_SAIDA)

    print(f"Graficos salvos em: {PASTA_SAIDA.resolve()}")


if __name__ == "__main__":
    main()
