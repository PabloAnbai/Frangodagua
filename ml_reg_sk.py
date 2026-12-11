import numpy as np
import pandas as pd
from sklearn import metrics as me
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

import preprocessamento


MODELOS_REGRESSAO = (
    "lasso",
    "elastic_net",
    "ridge",
    "svr_linear",
    "svr_rbf",
    "random_forest",
    "gradient_boosting",
    "extra_trees",
    "mlp",
)

ler_csv = preprocessamento.ler_csv


def preparar_dataset(arquivo, target_column=None, encodings=None):
    df_bruto = preprocessamento.carregar_dataframe(arquivo)
    df, _tem_cabecalho = preprocessamento.detectar_cabecalho(df_bruto)

    if df.empty:
        raise ValueError("O arquivo não contém colunas de dados.")
    if target_column is None:
        target_column = len(df.columns) - 1
    if not isinstance(target_column, int) or not 0 <= target_column < len(df.columns):
        raise ValueError("A coluna Target selecionada não existe no arquivo.")

    atributo_indices = [idx for idx in range(len(df.columns)) if idx != target_column]
    if not atributo_indices:
        raise ValueError("O arquivo precisa ter ao menos uma coluna de atributos.")

    colunas_info = preprocessamento.inspecionar_colunas(df)
    encodings_resolvidos = preprocessamento.resolver_encodings(
        colunas_info, atributo_indices, encodings
    )
    df_atributos, mascara_validas, avisos = preprocessamento.preparar_atributos(
        df, colunas_info, encodings_resolvidos
    )

    nome_target = colunas_info[target_column]["nome"]
    serie_target = df.iloc[:, target_column].loc[mascara_validas].reset_index(drop=True)
    eh_nulo_target = serie_target.map(preprocessamento._eh_nulo)
    target_numerico = pd.to_numeric(
        serie_target.where(~eh_nulo_target, np.nan), errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)
    eh_sujeira_target = (~eh_nulo_target) & target_numerico.isna()

    if eh_sujeira_target.any():
        exemplos = []
        vistos = set()
        for valor in serie_target[eh_sujeira_target]:
            texto = valor.strip() if isinstance(valor, str) else str(valor)
            if texto not in vistos:
                exemplos.append(texto)
                vistos.add(texto)
            if len(exemplos) >= 5:
                break
        exemplos_fmt = ", ".join(repr(e) for e in exemplos)
        raise ValueError(
            f"A coluna Target ('{nome_target}') precisa ser numérica para regressão. "
            f"Valores inválidos encontrados: {exemplos_fmt}."
        )

    if eh_nulo_target.any():
        qtd_nulos = int(eh_nulo_target.sum())
        avisos.append(
            f"Coluna Target '{nome_target}': {qtd_nulos} linha(s) descartada(s) por conter valor nulo."
        )
        df_atributos = df_atributos.loc[~eh_nulo_target].reset_index(drop=True)
        target_numerico = target_numerico.loc[~eh_nulo_target].reset_index(drop=True)

    if df_atributos.empty:
        raise ValueError("Nenhum dado numérico válido foi encontrado na coluna Target.")

    info_por_indice = {item["indice"]: item for item in colunas_info}
    encodings_aplicados = {
        info_por_indice[idx]["nome"]: estrategia
        for idx, estrategia in encodings_resolvidos.items()
    }

    return (
        df_atributos,
        target_numerico.astype(float).values,
        colunas_info,
        encodings_resolvidos,
        encodings_aplicados,
        avisos,
    )


def ler_arquivo(arquivo, target_column=None):
    df_atributos, target_values, *_ = preparar_dataset(arquivo, target_column)
    return df_atributos.values, target_values


def executar(
    arquivo,
    test_size=0.2,
    modelo=None,
    configuracoes=None,
    target_column=None,
    encodings=None,
):
    if modelo is not None and modelo not in MODELOS_REGRESSAO:
        raise ValueError("Modelo inválido para regressão.")

    (
        df_atributos,
        target,
        colunas_info,
        encodings_resolvidos,
        encodings_aplicados,
        avisos,
    ) = preparar_dataset(arquivo, target_column, encodings)

    x_treino, x_teste, y_treino, y_teste = train_test_split(
        df_atributos,
        target,
        test_size=test_size,
        random_state=42,
    )

    col_num, col_oh, col_ord = preprocessamento.agrupar_colunas_por_encoding(
        colunas_info, encodings_resolvidos
    )

    modelos = {}
    configuracoes = configuracoes or {}

    estimadores_escalados = {
        "lasso": (Lasso, lambda p: p),
        "elastic_net": (ElasticNet, lambda p: p),
        "ridge": (Ridge, lambda p: p),
        "svr_linear": (SVR, lambda p: {**p, "kernel": "linear"}),
        "svr_rbf": (SVR, lambda p: {**p, "kernel": "rbf"}),
        "mlp": (MLPRegressor, lambda p: p),
    }

    for nome, (classe_estimador, ajustar_params) in estimadores_escalados.items():
        if modelo in (None, nome):
            parametros = ajustar_params(dict(configuracoes.get(nome, {})))
            prep = preprocessamento.montar_preprocessador(
                col_num, col_oh, col_ord, escalar_numericas=True
            )
            pipeline = Pipeline(
                [("prep", prep), ("modelo", classe_estimador(**parametros))]
            )
            pipeline.fit(x_treino, y_treino)
            pred = pipeline.predict(x_teste)
            modelos[nome] = metricas(y_teste, pred)

    estimadores_nao_escalados = {
        "random_forest": (
            RandomForestRegressor,
            configuracoes.get(
                "random_forest_regressao",
                configuracoes.get("random_forest", {}),
            ),
        ),
        "gradient_boosting": (
            GradientBoostingRegressor,
            configuracoes.get("gradient_boosting", {}),
        ),
        "extra_trees": (
            ExtraTreesRegressor,
            configuracoes.get("extra_trees", {}),
        ),
    }

    for nome, (classe_estimador, parametros) in estimadores_nao_escalados.items():
        if modelo in (None, nome):
            prep = preprocessamento.montar_preprocessador(
                col_num, col_oh, col_ord, escalar_numericas=False
            )
            pipeline = Pipeline(
                [("prep", prep), ("modelo", classe_estimador(**dict(parametros)))]
            )
            pipeline.fit(x_treino, y_treino)
            pred = pipeline.predict(x_teste)
            modelos[nome] = metricas(y_teste, pred)

    return {
        "modelos": modelos,
        "encodings_aplicados": encodings_aplicados,
        "avisos": avisos,
    }


def metricas(y_teste, y_pred):
    mae = me.mean_absolute_error(y_teste, y_pred)
    mse = me.mean_squared_error(y_teste, y_pred)
    return {
        "mae": round(float(mae), 4),
        "mse": round(float(mse), 4),
        "rmse": round(float(np.sqrt(mse)), 4),
        "r2": round(float(me.r2_score(y_teste, y_pred)), 4),
    }
