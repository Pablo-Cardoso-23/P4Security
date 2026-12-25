from __future__ import annotations

import io
import json
import math
import os
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if not (Path.cwd() / "models").exists() and (ROOT_DIR / "models").exists():
    os.chdir(ROOT_DIR)

from src.db_despachos import (  # noqa: E402
    carregar_delegacoes_cenario,
    inicializar_banco,
    listar_historico_despachos,
    salvar_delegacao,
)
from src.otimizacao import (  # noqa: E402
    ARQUIVO_METADADOS,
    VELOCIDADE_MEDIA_KMH,
    calcular_baseline_fixo,
    carregar_artefatos,
    otimizar_alocacao_viaturas,
    prever_risco_cenario,
)

OPCOES_UF = ["DF", "GO", "MG"]

PADRAO_VIATURAS_UF = {
    "DF": 4,
    "GO": 12,
    "MG": 20,
}

TURNOS_6H = {
    0: "Madrugada (00h-05h)",
    1: "Manhã (06h-11h)",
    2: "Tarde (12h-17h)",
    3: "Noite (18h-23h)",
}

MODOS_BASEAMENTO = {
    "uop": "Postos PRF (UOP)",
    "trechos": "Patrulhamento avançado (trechos 5 km)",
}

COLUNAS_OBRIGATORIAS_PRF = {
    "id",
    "pesid",
    "data_inversa",
    "horario",
    "uf",
    "br",
    "km",
    "latitude",
    "longitude",
    "uop",
}

# Paleta escura tatica (azul claro + amarelo + verde discreto para delegadas)
COR_FUNDO_ESCURO = "#060B16"
COR_SUPERFICIE = "#0E172A"
COR_AZUL_CLARO = "#38BDF8"
COR_AZUL_MEDIO = "#0EA5E9"
COR_AMARELO = "#FACC15"
COR_AMARELO_CLARO = "#FEF08A"
COR_VERDE_DELEGADA = "#22C55E"
COR_LINHA_CONEXAO = "rgba(56, 189, 248, 0.40)"
COR_TEXTO_CLARO = "#E2E8F0"
COR_BORDA_AZUL = "rgba(56, 189, 248, 0.35)"
COR_FUNDO_LEGENDA = "rgba(14, 23, 42, 0.88)"

STATUS_PENDENTE = "Aguardando envio"
STATUS_DELEGADA = "Viatura delegada"


st.set_page_config(
    page_title="P4Security - Alocação Preventiva de Viaturas PRF",
    layout="wide",
    initial_sidebar_state="expanded",
)


def aplicar_estilo_css() -> None:
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.5rem;
                padding-bottom: 2rem;
            }
            .p4-header {
                border-bottom: 1px solid rgba(56, 189, 248, 0.25);
                padding-bottom: 0.95rem;
                margin-bottom: 1.35rem;
            }
            .p4-title {
                color: #F8FAFC;
                font-size: 1.78rem;
                font-weight: 700;
                letter-spacing: -0.015em;
                margin: 0;
            }
            .p4-title-accent {
                color: #38BDF8;
            }
            .p4-subtitle {
                color: #94A3B8;
                font-size: 0.94rem;
                margin-top: 0.35rem;
                margin-bottom: 0;
            }
            .p4-subtitle strong {
                color: #E2E8F0;
            }
            .p4-kpi-card {
                background-color: #0E172A;
                border: 1px solid rgba(56, 189, 248, 0.25);
                border-top: 3px solid #38BDF8;
                border-radius: 8px;
                padding: 0.95rem 1.1rem;
                height: 100%;
                box-shadow: 0 0 18px rgba(56, 189, 248, 0.08);
            }
            .p4-kpi-card-amarelo {
                border-top-color: #FACC15;
                box-shadow: 0 0 18px rgba(250, 204, 21, 0.08);
            }
            .p4-kpi-label {
                color: #94A3B8;
                font-size: 0.76rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                margin-bottom: 0.35rem;
            }
            .p4-kpi-value {
                color: #38BDF8;
                font-size: 1.52rem;
                font-weight: 700;
                line-height: 1.2;
            }
            .p4-kpi-value-amarelo {
                color: #FACC15;
            }
            .p4-kpi-sub {
                color: #94A3B8;
                font-size: 0.78rem;
                margin-top: 0.3rem;
            }
            .p4-compare-card {
                background-color: #0E172A;
                border: 1px solid rgba(56, 189, 248, 0.25);
                border-left: 4px solid #FACC15;
                border-radius: 8px;
                padding: 0.85rem 1.15rem;
                margin-top: 0.9rem;
                box-shadow: 0 0 16px rgba(56, 189, 248, 0.07);
            }
            .p4-compare-label {
                color: #94A3B8;
                font-size: 0.74rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.06em;
            }
            .p4-compare-headline {
                color: #F8FAFC;
                font-size: 1.05rem;
                font-weight: 600;
                margin-top: 0.2rem;
            }
            .p4-compare-highlight {
                color: #FACC15;
                font-weight: 700;
            }
            .p4-compare-detail {
                color: #94A3B8;
                font-size: 0.84rem;
                margin-top: 0.25rem;
            }
            .p4-compare-detail strong {
                color: #E2E8F0;
            }
            .p4-section-title {
                color: #E2E8F0;
                font-size: 1.08rem;
                font-weight: 600;
                letter-spacing: 0.01em;
                border-left: 3px solid #38BDF8;
                padding-left: 0.65rem;
                margin-top: 1.35rem;
                margin-bottom: 0.7rem;
            }
            .p4-despacho-row {
                background-color: #0E172A;
                border: 1px solid rgba(56, 189, 248, 0.20);
                border-radius: 8px;
                padding: 0.7rem 0.95rem;
                margin-bottom: 0.45rem;
            }
            .p4-despacho-row-delegada {
                border-color: rgba(34, 197, 94, 0.45);
            }
            .p4-badge {
                display: inline-block;
                padding: 0.14rem 0.55rem;
                border-radius: 999px;
                font-size: 0.72rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.04em;
            }
            .p4-badge-alta {
                background-color: rgba(250, 204, 21, 0.16);
                color: #FACC15;
                border: 1px solid rgba(250, 204, 21, 0.45);
            }
            .p4-badge-media {
                background-color: rgba(56, 189, 248, 0.16);
                color: #38BDF8;
                border: 1px solid rgba(56, 189, 248, 0.45);
            }
            .p4-badge-baixa {
                background-color: rgba(148, 163, 184, 0.14);
                color: #CBD5E1;
                border: 1px solid rgba(148, 163, 184, 0.35);
            }
            .p4-status-pill {
                display: inline-block;
                margin-left: 0.45rem;
                padding: 0.12rem 0.5rem;
                border-radius: 4px;
                font-size: 0.72rem;
                font-weight: 600;
            }
            .p4-status-pendente {
                background-color: rgba(148, 163, 184, 0.12);
                color: #94A3B8;
            }
            .p4-status-delegada {
                background-color: rgba(34, 197, 94, 0.16);
                color: #4ADE80;
            }
            .p4-despacho-titulo {
                color: #F8FAFC;
                font-weight: 600;
                font-size: 0.94rem;
                margin-top: 0.25rem;
            }
            .p4-despacho-meta {
                color: #94A3B8;
                font-size: 0.82rem;
                margin-top: 0.15rem;
            }
            .p4-model-stamp {
                color: #94A3B8;
                font-size: 0.76rem;
                border-top: 1px solid rgba(56, 189, 248, 0.18);
                padding-top: 0.6rem;
                margin-top: 0.6rem;
                line-height: 1.5;
            }
            div[data-testid="stDownloadButton"] > button {
                border: 1px solid rgba(56, 189, 248, 0.45);
                background-color: #0E172A;
                color: #E2E8F0;
            }
            div[data-testid="stDownloadButton"] > button:hover {
                border-color: #38BDF8;
                color: #38BDF8;
                box-shadow: 0 0 12px rgba(56, 189, 248, 0.20);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Carregando modelo e base de trechos...")
def carregar_artefatos_cacheados():
    return carregar_artefatos()


@st.cache_data(show_spinner="Calculando pontos críticos e posicionamento das viaturas...")
def executar_cenario_otimizacao(
    uf: str,
    data_iso: str,
    turno_6h: int,
    modo_bases: str,
    n_viaturas: int,
) -> dict:
    modelo, metadados, snapshot = carregar_artefatos_cacheados()
    data_ts = pd.Timestamp(data_iso)
    df_risco = prever_risco_cenario(
        snapshot=snapshot,
        modelo=modelo,
        metadados=metadados,
        uf=uf,
        data_cenario=data_ts,
        turno_6h=turno_6h,
    )
    resultado = otimizar_alocacao_viaturas(
        df_risco=df_risco,
        n_viaturas=n_viaturas,
        modo_bases=modo_bases,
    )
    if "viaturas_alocadas" not in resultado["df_bases"].columns:
        resultado["df_bases"]["viaturas_alocadas"] = 1
    resultado["baseline"] = calcular_baseline_fixo(
        df_risco=df_risco,
        n_viaturas=n_viaturas,
        modo_bases=modo_bases,
    )
    resultado["total_trechos_uf"] = int(len(df_risco))
    return resultado


@st.cache_data
def carregar_metadados_json() -> dict:
    caminho = ROOT_DIR / ARQUIVO_METADADOS
    with open(caminho, "r", encoding="utf-8") as f:
        return json.load(f)


def formatar_carimbo_modelo(metadados_json: dict) -> str:
    versao = metadados_json.get("versao_modelo", "v1.0")

    raw_treino = metadados_json.get("data_treinamento")
    treino_fmt = "-"
    if raw_treino:
        try:
            treino_fmt = datetime.strptime(str(raw_treino), "%Y-%m-%d %H:%M:%S").strftime(
                "%d/%m/%Y %H:%M"
            )
        except ValueError:
            treino_fmt = str(raw_treino)

    raw_corte = metadados_json.get("data_corte_dados")
    corte_fmt = "-"
    if raw_corte:
        try:
            corte_fmt = datetime.strptime(str(raw_corte)[:10], "%Y-%m-%d").strftime("%d/%m/%Y")
        except ValueError:
            corte_fmt = str(raw_corte)

    return f"Modelo: {versao} | Treinado em: {treino_fmt} | Dados até: {corte_fmt}"


def validar_csv_prf(conteudo_bytes: bytes) -> tuple[bool, list[str]]:
    """Valida se o CSV enviado segue o formato da PRF e possui as colunas obrigatórias."""
    try:
        df_header = pd.read_csv(
            io.BytesIO(conteudo_bytes),
            sep=";",
            encoding="latin1",
            nrows=0,
        )
    except Exception:
        return False, sorted(COLUNAS_OBRIGATORIAS_PRF)

    colunas_encontradas = {str(c).strip().lower() for c in df_header.columns}
    faltantes = sorted(COLUNAS_OBRIGATORIAS_PRF - colunas_encontradas)
    return len(faltantes) == 0, faltantes


def calcular_limites_viaturas(snapshot: pd.DataFrame, uf: str, modo_bases: str) -> tuple[int, int]:
    """Retorna (total_bases_distintas, valor_padrao_uf) sem teto artificial."""
    sub = snapshot[(snapshot["uf"] == uf) & (snapshot["turno_6h"] == 0)]
    if modo_bases == "uop" and "uop" in sub.columns:
        total_bases = int(sub["uop"].nunique())
    else:
        total_bases = int(sub["trecho_5km"].nunique()) if "trecho_5km" in sub.columns else int(len(sub))

    padrao = int(PADRAO_VIATURAS_UF.get(uf, 5))
    return total_bases, padrao


def calcular_zoom_mapa(lats: pd.Series, lons: pd.Series) -> tuple[float, float, float]:
    lat_centro = float(lats.mean())
    lon_centro = float(lons.mean())
    span = max(float(lats.max() - lats.min()), float(lons.max() - lons.min()), 0.05)

    if span < 0.8:
        zoom = 9.2
    elif span < 2.0:
        zoom = 7.6
    elif span < 5.0:
        zoom = 6.3
    elif span < 8.5:
        zoom = 5.5
    else:
        zoom = 5.0

    return lat_centro, lon_centro, zoom


def classificar_prioridades(df_bases: pd.DataFrame) -> list[str]:
    total = len(df_bases)
    if total == 0:
        return []
    if total == 1:
        return ["Alta"]
    if total == 2:
        return ["Alta", "Média"]

    corte_alta = math.ceil(total / 3)
    corte_media = math.ceil(2 * total / 3)
    prioridades: list[str] = []
    for idx in range(total):
        if idx < corte_alta:
            prioridades.append("Alta")
        elif idx < corte_media:
            prioridades.append("Média")
        else:
            prioridades.append("Baixa")
    return prioridades


def chave_toggle_delegacao(cenario_key: str, id_base: str) -> str:
    return f"deleg_{cenario_key}_{id_base}"


def ao_alterar_delegacao(cenario_dict: dict, id_base: str, widget_key: str) -> None:
    delegada = bool(st.session_state.get(widget_key, False))
    salvar_delegacao(cenario_dict, id_base, delegada)


def sincronizar_delegacoes_com_banco(
    cenario_dict: dict,
    cenario_key: str,
    ids_bases: list[str],
) -> dict[str, str]:
    delegadas_banco = carregar_delegacoes_cenario(cenario_dict)
    status_por_base: dict[str, str] = {}

    for id_base in ids_bases:
        widget_key = chave_toggle_delegacao(cenario_key, id_base)
        if widget_key not in st.session_state:
            st.session_state[widget_key] = id_base in delegadas_banco
        status_por_base[id_base] = (
            STATUS_DELEGADA if bool(st.session_state[widget_key]) else STATUS_PENDENTE
        )

    return status_por_base


def construir_mapa_alocacao(
    df_atribuicoes: pd.DataFrame,
    df_bases: pd.DataFrame,
    status_por_base: dict[str, str] | None = None,
) -> go.Figure:
    fig = go.Figure()
    status_por_base = status_por_base or {}

    # 1. Linhas conectando cada base selecionada aos trechos atendidos
    linha_lats: list[float | None] = []
    linha_lons: list[float | None] = []
    for row in df_atribuicoes.itertuples(index=False):
        linha_lats.extend([row.lat_base, row.lat_trecho, None])
        linha_lons.extend([row.lon_base, row.lon_trecho, None])

    fig.add_trace(
        go.Scattermap(
            name="Área atendida",
            lat=linha_lats,
            lon=linha_lons,
            mode="lines",
            line=dict(width=1.4, color=COR_LINHA_CONEXAO),
            hoverinfo="skip",
        )
    )

    # 2. Trechos de 5 km coloridos e dimensionados por prob_risco
    prob = df_atribuicoes["prob_risco"].to_numpy(dtype=float)
    p_min = float(np.min(prob))
    p_max = float(np.max(prob))
    denom = max(p_max - p_min, 1e-9)
    tamanhos = 7.0 + ((prob - p_min) / denom) * 14.0

    hover_trechos = [
        (
            f"<b>{row.trecho_5km}</b><br>"
            f"BR-{int(row.br):03d} | km {int(row.faixa_km_5)}<br>"
            f"Chance de sinistro no turno: {row.prob_risco:.2%}<br>"
            f"Base responsável: {row.id_base}<br>"
            f"Distância até a base: {row.dist_km:.1f} km<br>"
            f"Tempo estimado de chegada: {row.tempo_est_min:.1f} min"
        )
        for row in df_atribuicoes.itertuples(index=False)
    ]

    escala_tatica = [
        [0.0, COR_AZUL_MEDIO],
        [0.35, COR_AZUL_CLARO],
        [0.72, COR_AMARELO],
        [1.0, COR_AMARELO_CLARO],
    ]

    fig.add_trace(
        go.Scattermap(
            name="Trechos monitorados",
            lat=df_atribuicoes["lat_trecho"],
            lon=df_atribuicoes["lon_trecho"],
            mode="markers",
            marker=dict(
                size=tamanhos,
                color=prob,
                colorscale=escala_tatica,
                cmin=p_min,
                cmax=p_max,
                opacity=0.90,
                colorbar=dict(
                    title=dict(
                        text="Chance de sinistro (%)",
                        font=dict(color=COR_TEXTO_CLARO, size=12),
                    ),
                    tickfont=dict(color=COR_TEXTO_CLARO, size=11),
                    tickformat=".2%",
                    thickness=14,
                    len=0.72,
                    x=0.99,
                    xanchor="right",
                    bgcolor=COR_FUNDO_LEGENDA,
                    bordercolor=COR_BORDA_AZUL,
                    borderwidth=1,
                ),
            ),
            text=hover_trechos,
            hovertemplate="%{text}<extra></extra>",
        )
    )

    # 3. Destaque das bases selecionadas (pendentes em amarelo, delegadas em verde discreto)
    df_bases_plot = df_bases.copy()
    df_bases_plot["status_delegacao"] = df_bases_plot["id_base"].map(
        lambda x: status_por_base.get(str(x), STATUS_PENDENTE)
    )

    fig.add_trace(
        go.Scattermap(
            name="Halo bases",
            lat=df_bases_plot["latitude"],
            lon=df_bases_plot["longitude"],
            mode="markers",
            marker=dict(size=21, color=COR_FUNDO_ESCURO, opacity=0.95),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    def montar_hover_bases(df_sub: pd.DataFrame) -> list[str]:
        return [
            (
                f"<b>Local: {row.id_base}</b><br>"
                f"Situação: {row.status_delegacao}<br>"
                f"Viaturas alocadas: {int(getattr(row, 'viaturas_alocadas', 1))}<br>"
                f"Rodovia: BR-{int(row.br):03d} | Tipo: {row.tipo_base}<br>"
                f"Trechos sob responsabilidade: {int(row.trechos_cobertos)}<br>"
                f"Ocorrências esperadas na área: {row.risco_acumulado:.2f}<br>"
                f"Tempo médio de chegada: {row.dist_media_km / VELOCIDADE_MEDIA_KMH * 60.0:.1f} min "
                f"({row.dist_media_km:.1f} km)"
            )
            for row in df_sub.itertuples(index=False)
        ]

    bases_pendentes = df_bases_plot[df_bases_plot["status_delegacao"] != STATUS_DELEGADA]
    bases_delegadas = df_bases_plot[df_bases_plot["status_delegacao"] == STATUS_DELEGADA]

    if not bases_pendentes.empty:
        fig.add_trace(
            go.Scattermap(
                name="Local recomendado",
                lat=bases_pendentes["latitude"],
                lon=bases_pendentes["longitude"],
                mode="markers",
                marker=dict(size=13, color=COR_AMARELO, opacity=1.0),
                text=montar_hover_bases(bases_pendentes),
                hovertemplate="%{text}<extra></extra>",
            )
        )

    if not bases_delegadas.empty:
        fig.add_trace(
            go.Scattermap(
                name="Viatura delegada",
                lat=bases_delegadas["latitude"],
                lon=bases_delegadas["longitude"],
                mode="markers",
                marker=dict(size=13, color=COR_VERDE_DELEGADA, opacity=1.0),
                text=montar_hover_bases(bases_delegadas),
                hovertemplate="%{text}<extra></extra>",
            )
        )

    lat_centro, lon_centro, zoom = calcular_zoom_mapa(
        df_atribuicoes["lat_trecho"],
        df_atribuicoes["lon_trecho"],
    )

    fig.update_layout(
        map=dict(
            style="carto-darkmatter",
            center=dict(lat=lat_centro, lon=lon_centro),
            zoom=zoom,
        ),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor=COR_FUNDO_ESCURO,
        margin=dict(l=0, r=0, t=0, b=0),
        height=560,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor=COR_FUNDO_LEGENDA,
            bordercolor=COR_BORDA_AZUL,
            borderwidth=1,
            font=dict(color=COR_TEXTO_CLARO, size=12),
        ),
    )
    return fig


def renderizar_kpi_card(
    titulo: str,
    valor: str,
    subtitulo: str,
    destaque: str = "azul",
) -> None:
    classe_card = "p4-kpi-card p4-kpi-card-amarelo" if destaque == "amarelo" else "p4-kpi-card"
    classe_valor = "p4-kpi-value p4-kpi-value-amarelo" if destaque == "amarelo" else "p4-kpi-value"
    st.markdown(
        f"""
        <div class="{classe_card}">
            <div class="p4-kpi-label">{titulo}</div>
            <div class="{classe_valor}">{valor}</div>
            <div class="p4-kpi-sub">{subtitulo}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def renderizar_comparativo_baseline(
    dist_otim: float,
    tempo_otim: float,
    baseline: dict,
) -> None:
    dist_base = float(baseline["dist_ponderada_media_km"])
    tempo_base = float(baseline["tempo_medio_resposta_min"])
    reducao_pct = ((dist_base - dist_otim) / dist_base * 100.0) if dist_base > 0 else 0.0
    ganho_min = max(0.0, tempo_base - tempo_otim)

    if reducao_pct >= 0.05:
        pct_fmt = f"{reducao_pct:.1f}%".replace(".", ",")
        manchete = (
            f'Redução estimada de <span class="p4-compare-highlight">{pct_fmt}</span> '
            f"na distância média de resposta em relação ao baseamento fixo histórico"
        )
    else:
        manchete = (
            "Alocação otimizada com desempenho equivalente ao baseamento fixo histórico neste cenário"
        )

    st.markdown(
        f"""
        <div class="p4-compare-card">
            <div class="p4-compare-label">Comparativo: Antes vs. Depois da otimização</div>
            <div class="p4-compare-headline">{manchete}</div>
            <div class="p4-compare-detail">
                Antes (baseamento fixo histórico): <strong>{dist_base:.2f} km</strong> ({tempo_base:.1f} min)
                &nbsp;|&nbsp;
                Depois (alocação otimizada): <strong>{dist_otim:.2f} km</strong> ({tempo_otim:.1f} min)
                &nbsp;|&nbsp;
                Ganho estimado no tempo de chegada: <strong>-{ganho_min:.1f} min</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    aplicar_estilo_css()
    inicializar_banco()

    try:
        _, _, snapshot = carregar_artefatos_cacheados()
        metadados_json = carregar_metadados_json()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    carimbo_modelo = formatar_carimbo_modelo(metadados_json)

    # Barra lateral: controles do cenario e retreinamento
    with st.sidebar:
        st.markdown("### Parâmetros do cenário")
        st.caption("Configure a unidade federativa, data, turno e recursos operacionais.")

        uf = st.selectbox(
            "Unidade Federativa (UF)",
            options=OPCOES_UF,
            index=0,
        )

        data_cenario = st.date_input(
            "Data do cenário",
            value=date.today(),
            format="DD/MM/YYYY",
        )

        turno_6h = st.selectbox(
            "Turno de 6 horas",
            options=list(TURNOS_6H.keys()),
            format_func=lambda k: TURNOS_6H[k],
            index=3,
        )

        modo_bases = st.radio(
            "Modo de baseamento",
            options=list(MODOS_BASEAMENTO.keys()),
            format_func=lambda k: MODOS_BASEAMENTO[k],
            index=0,
        )

        total_bases_modo, viaturas_padrao = calcular_limites_viaturas(snapshot, uf, modo_bases)
        n_viaturas = int(
            st.number_input(
                "Viaturas disponíveis",
                min_value=1,
                max_value=200,
                value=viaturas_padrao,
                step=1,
                key=f"n_viaturas_{uf}",
                help="Informe livremente o efetivo de viaturas disponíveis para o turno (1 a 200).",
            )
        )
        if n_viaturas > total_bases_modo:
            excedentes = n_viaturas - total_bases_modo
            rotulo_modo = "postos PRF (UOP)" if modo_bases == "uop" else "trechos de 5 km"
            st.caption(
                f"Existem {total_bases_modo} bases distintas ({rotulo_modo}) em {uf}. "
                f"Todas serão ativadas e {excedentes} viatura(s) excedente(s) serão distribuídas "
                f"como reforço proporcional ao risco."
            )

        st.divider()
        st.caption(
            "Distribuição automática calculada para reduzir o tempo de chegada às áreas de maior risco."
        )

        with st.expander("Atualização da base e retreinamento", expanded=False):
            arquivo_csv = st.file_uploader(
                "Enviar novo CSV da PRF (opcional)",
                type=["csv"],
                help="Arquivo separado por ponto e vírgula (;) no padrão de dados abertos da PRF.",
            )
            if arquivo_csv is not None:
                conteudo = arquivo_csv.getvalue()
                valido, faltantes = validar_csv_prf(conteudo)
                if not valido:
                    st.error(
                        "CSV inválido. Colunas obrigatórias ausentes: " + ", ".join(faltantes)
                    )
                else:
                    st.success("Formato validado. Pronto para salvar na base bruta.")
                    if st.button("Salvar CSV em dados_brutos/", width="stretch"):
                        nome_seguro = Path(arquivo_csv.name).name
                        destino = ROOT_DIR / "dados_brutos" / nome_seguro
                        destino.parent.mkdir(parents=True, exist_ok=True)
                        destino.write_bytes(conteudo)
                        st.success(f"Arquivo salvo em dados_brutos/{nome_seguro}.")

            st.caption(
                "Atenção: o retreinamento completo executa ETL, geração de variáveis e treinamento "
                "do modelo, podendo levar alguns minutos."
            )
            if st.button("Retreinar modelo com dados atuais", width="stretch"):
                with st.spinner("Executando pipeline completo de retreinamento..."):
                    proc = subprocess.run(
                        [sys.executable, str(ROOT_DIR / "src" / "retreinar_pipeline.py")],
                        cwd=ROOT_DIR,
                        capture_output=True,
                        text=True,
                    )
                if proc.returncode == 0:
                    st.cache_resource.clear()
                    st.cache_data.clear()
                    st.success("Retreinamento concluído com sucesso. Recarregando painel...")
                    st.rerun()
                else:
                    detalhe = (proc.stderr or proc.stdout or "Erro desconhecido.").strip()
                    st.error(f"Falha no retreinamento:\n{detalhe[-1200:]}")

        st.markdown(
            f'<div class="p4-model-stamp">{carimbo_modelo}</div>',
            unsafe_allow_html=True,
        )

    # Cabecalho principal com destaque do numero 4 em amarelo
    st.markdown(
        f"""
        <div class="p4-header">
            <h1 class="p4-title"><span class="p4-title-accent">P<span style="color: #FACC15;">4</span>Security</span> — Alocação Preventiva de Viaturas</h1>
            <p class="p4-subtitle">
                Cenário ativo: <strong>{uf}</strong> | {data_cenario.strftime("%d/%m/%Y")} |
                {TURNOS_6H[turno_6h]} | {MODOS_BASEAMENTO[modo_bases]} | {n_viaturas} viatura(s)
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        resultado = executar_cenario_otimizacao(
            uf=uf,
            data_iso=data_cenario.isoformat(),
            turno_6h=turno_6h,
            modo_bases=modo_bases,
            n_viaturas=n_viaturas,
        )
    except Exception as exc:
        st.error(f"Falha ao calcular a alocação para o cenário selecionado: {exc}")
        st.stop()

    df_bases: pd.DataFrame = resultado["df_bases"].copy()
    if "viaturas_alocadas" not in df_bases.columns:
        df_bases["viaturas_alocadas"] = 1
    df_bases["viaturas_alocadas"] = df_bases["viaturas_alocadas"].fillna(1).astype(int)
    df_atribuicoes: pd.DataFrame = resultado["df_atribuicoes"].copy()
    baseline: dict = resultado["baseline"]
    risco_total_coberto = float(df_atribuicoes["prob_risco"].sum())
    n_trechos_cobertos = int(len(df_atribuicoes))

    # Estado de delegacao sincronizado com SQLite antes do mapa
    cenario_dict = {
        "data_cenario": data_cenario.isoformat(),
        "turno_6h": int(turno_6h),
        "uf": uf,
        "modo_bases": modo_bases,
        "n_viaturas": int(n_viaturas),
    }
    cenario_key = f"{uf}|{data_cenario.isoformat()}|{turno_6h}|{modo_bases}|{n_viaturas}"
    ids_bases = [str(b) for b in df_bases["id_base"].tolist()]
    status_por_base = sincronizar_delegacoes_com_banco(cenario_dict, cenario_key, ids_bases)

    plano_label = "Ideal" if str(resultado["status"]) == "OPTIMAL" else "Viável"
    ocorrencias_fmt = f"{risco_total_coberto:.2f}".replace(".", ",") + " evento(s)"

    # Cartoes de KPI
    col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)
    with col_kpi1:
        renderizar_kpi_card(
            "Plano de alocação",
            plano_label,
            f"{n_viaturas} viatura(s) distribuída(s) em {len(df_bases)} base(s)",
            destaque="amarelo",
        )
    with col_kpi2:
        renderizar_kpi_card(
            "Distância média de apoio",
            f"{resultado['dist_ponderada_media_km']:.2f} km",
            "Distância estimada até os pontos de maior risco",
            destaque="azul",
        )
    with col_kpi3:
        renderizar_kpi_card(
            "Tempo médio de chegada",
            f"{resultado['tempo_medio_resposta_min']:.1f} min",
            "Estimativa considerando velocidade média de 80 km/h",
            destaque="azul",
        )
    with col_kpi4:
        renderizar_kpi_card(
            "Ocorrências esperadas no turno",
            ocorrencias_fmt,
            f"Soma de risco nos {n_trechos_cobertos} trechos monitorados",
            destaque="amarelo",
        )

    # Comparativo Antes vs. Depois da otimizacao
    renderizar_comparativo_baseline(
        dist_otim=float(resultado["dist_ponderada_media_km"]),
        tempo_otim=float(resultado["tempo_medio_resposta_min"]),
        baseline=baseline,
    )

    # Mapa interativo
    st.markdown(
        '<div class="p4-section-title">Mapa de pontos críticos e posicionamento das viaturas</div>',
        unsafe_allow_html=True,
    )
    fig_mapa = construir_mapa_alocacao(df_atribuicoes, df_bases, status_por_base)
    st.plotly_chart(fig_mapa, width="stretch")

    # Central de recomendacoes e despacho
    st.markdown(
        '<div class="p4-section-title">Central de recomendações e despacho</div>',
        unsafe_allow_html=True,
    )
    prioridades = classificar_prioridades(df_bases)
    total_recomendacoes = len(df_bases)
    total_delegadas = sum(
        1 for id_b in ids_bases if status_por_base.get(id_b) == STATUS_DELEGADA
    )

    st.caption(f"{total_delegadas} de {total_recomendacoes} viaturas delegadas neste turno")
    st.progress(total_delegadas / max(total_recomendacoes, 1))

    classe_badge_mapa = {
        "Alta": "p4-badge p4-badge-alta",
        "Média": "p4-badge p4-badge-media",
        "Baixa": "p4-badge p4-badge-baixa",
    }

    for idx, row in enumerate(df_bases.itertuples(index=False)):
        id_base = str(row.id_base)
        prioridade = prioridades[idx]
        tempo_medio_base = float(row.dist_media_km) / VELOCIDADE_MEDIA_KMH * 60.0
        delegada_atual = status_por_base.get(id_base) == STATUS_DELEGADA
        widget_key = chave_toggle_delegacao(cenario_key, id_base)

        classe_row = (
            "p4-despacho-row p4-despacho-row-delegada" if delegada_atual else "p4-despacho-row"
        )
        classe_status = (
            "p4-status-pill p4-status-delegada"
            if delegada_atual
            else "p4-status-pill p4-status-pendente"
        )
        texto_status = STATUS_DELEGADA if delegada_atual else STATUS_PENDENTE
        br_fmt = f"BR-{int(row.br):03d}" if pd.notna(row.br) else "-"
        qtd_vtr_base = int(getattr(row, "viaturas_alocadas", 1))

        col_info, col_acao = st.columns([3.4, 1.3], vertical_alignment="center")
        with col_info:
            st.markdown(
                f"""
                <div class="{classe_row}">
                    <div>
                        <span class="{classe_badge_mapa[prioridade]}">Prioridade {prioridade}</span>
                        <span class="{classe_status}">{texto_status}</span>
                    </div>
                    <div class="p4-despacho-titulo">{id_base} ({br_fmt}) — {qtd_vtr_base} viatura(s)</div>
                    <div class="p4-despacho-meta">
                        {int(row.trechos_cobertos)} trechos cobertos |
                        Tempo médio de chegada: {tempo_medio_base:.1f} min ({row.dist_media_km:.1f} km) |
                        Ocorrências esperadas: {row.risco_acumulado:.2f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_acao:
            st.toggle(
                "Viatura delegada para este local",
                key=widget_key,
                on_change=ao_alterar_delegacao,
                args=(cenario_dict, id_base, widget_key),
            )

    # Tabela resumo e download do CSV com situacao de delegacao
    df_atribuicoes_export = df_atribuicoes.copy()
    df_atribuicoes_export["situacao_viatura"] = df_atribuicoes_export["id_base"].map(
        lambda x: status_por_base.get(str(x), STATUS_PENDENTE)
    )

    col_tab_titulo, col_btn = st.columns([3, 1])
    with col_tab_titulo:
        st.markdown(
            '<div class="p4-section-title">Resumo das bases recomendadas</div>',
            unsafe_allow_html=True,
        )
    with col_btn:
        csv_atribuicoes = df_atribuicoes_export.to_csv(index=False).encode("utf-8")
        nome_csv = f"atribuicoes_{uf}_{data_cenario.strftime('%Y%m%d')}_turno{turno_6h}_{modo_bases}.csv"
        st.download_button(
            label="Baixar CSV de atribuições",
            data=csv_atribuicoes,
            file_name=nome_csv,
            mime="text/csv",
            width="stretch",
        )

    if "viaturas_alocadas" not in df_bases.columns:
        df_bases["viaturas_alocadas"] = 1
    cols_tabela = [
        "id_base",
        "viaturas_alocadas",
        "br",
        "trechos_cobertos",
        "risco_acumulado",
        "dist_media_km",
        "dist_max_km",
    ]
    df_tabela = df_bases[cols_tabela].copy()
    df_tabela.insert(
        1,
        "situacao",
        df_tabela["id_base"].map(
            lambda x: "Delegada" if status_por_base.get(str(x)) == STATUS_DELEGADA else "Pendente"
        ),
    )
    df_tabela["br"] = df_tabela["br"].apply(lambda x: f"BR-{int(x):03d}" if pd.notna(x) else "-")

    st.dataframe(
        df_tabela,
        width="stretch",
        hide_index=True,
        column_config={
            "id_base": st.column_config.TextColumn("Base recomendada"),
            "situacao": st.column_config.TextColumn("Situação"),
            "viaturas_alocadas": st.column_config.NumberColumn("Viaturas alocadas", format="%d"),
            "br": st.column_config.TextColumn("BR"),
            "trechos_cobertos": st.column_config.NumberColumn("Trechos cobertos", format="%d"),
            "risco_acumulado": st.column_config.NumberColumn("Ocorrências esperadas", format="%.4f"),
            "dist_media_km": st.column_config.NumberColumn("Distância média (km)", format="%.2f"),
            "dist_max_km": st.column_config.NumberColumn("Distância máxima (km)", format="%.2f"),
        },
    )

    # Historico de despachos persistidos em SQLite
    st.markdown("")
    with st.expander("Histórico de despachos registrados", expanded=False):
        df_hist = listar_historico_despachos(limite=50)
        if df_hist.empty:
            st.caption("Nenhum despacho registrado no banco de dados até o momento.")
        else:
            df_hist_exib = df_hist.copy()
            df_hist_exib["turno_6h"] = df_hist_exib["turno_6h"].map(
                lambda t: TURNOS_6H.get(int(t), str(t))
            )
            df_hist_exib["modo_bases"] = df_hist_exib["modo_bases"].map(
                lambda m: MODOS_BASEAMENTO.get(str(m), str(m))
            )
            st.dataframe(
                df_hist_exib,
                width="stretch",
                hide_index=True,
                column_config={
                    "id": st.column_config.NumberColumn("ID", format="%d"),
                    "data_cenario": st.column_config.TextColumn("Data do cenário"),
                    "turno_6h": st.column_config.TextColumn("Turno"),
                    "uf": st.column_config.TextColumn("UF"),
                    "modo_bases": st.column_config.TextColumn("Modo"),
                    "n_viaturas": st.column_config.NumberColumn("Viaturas", format="%d"),
                    "id_base": st.column_config.TextColumn("Base"),
                    "status": st.column_config.TextColumn("Situação"),
                    "atualizado_em": st.column_config.TextColumn("Atualizado em"),
                },
            )

    # Secao discreta de metricas do modelo com explicacao acessivel
    metricas_val = metadados_json.get("metricas_val_2026", {})
    with st.expander("Desempenho e confiabilidade do modelo preditivo", expanded=False):
        m1, m2, m3, m4 = st.columns(4)
        roc_auc = metricas_val.get("roc_auc")
        pr_auc = metricas_val.get("pr_auc")
        baseline_pr = metricas_val.get("baseline_pr_auc")
        top5 = metricas_val.get("captura_top_5pct")
        top10 = metricas_val.get("captura_top_10pct")

        with m1:
            st.metric("ROC-AUC (validação)", f"{roc_auc:.4f}" if roc_auc is not None else "-")
            st.caption(
                "Indica o quanto o sistema separa corretamente trechos de alto risco dos mais seguros (escala de 0,50 a 1,00)."
            )
        with m2:
            st.metric(
                "PR-AUC (validação)",
                f"{pr_auc:.4f}" if pr_auc is not None else "-",
                delta=f"Referência aleatória: {baseline_pr:.4f}" if baseline_pr is not None else None,
                delta_color="off",
            )
            ganho = (pr_auc / baseline_pr) if (pr_auc and baseline_pr) else None
            texto_pr = (
                f"Precisão para eventos raros: cerca de {ganho:.1f} vezes melhor do que priorizar trechos ao acaso."
                if ganho is not None
                else "Mede a precisão do alerta em eventos raros de sinistro."
            )
            st.caption(texto_pr)
        with m3:
            st.metric("Captura Top 5%", f"{top5:.2f}%" if top5 is not None else "-")
            st.caption(
                "Entre os 5% trechos mais críticos indicados pelo sistema, concentra-se mais de um terço dos sinistros reais."
            )
        with m4:
            st.metric("Captura Top 10%", f"{top10:.2f}%" if top10 is not None else "-")
            st.caption(
                "Entre os 10% trechos mais críticos indicados pelo sistema, ocorrem quase metade dos sinistros reais."
            )

        total_sinistros = metadados_json.get("total_sinistros_base")
        sinistros_txt = f"{int(total_sinistros):,}".replace(",", ".") if total_sinistros else "-"
        st.caption(
            f"{carimbo_modelo} | Sinistros únicos na base: {sinistros_txt} | "
            f"Variável prevista: {metadados_json.get('target', '-')} | "
            f"Melhor iteração LightGBM: {metadados_json.get('best_iteration', '-')}"
        )


if __name__ == "__main__":
    main()
