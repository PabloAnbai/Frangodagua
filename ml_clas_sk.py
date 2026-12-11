from collections import Counter

import numpy as np
from sklearn import metrics as me
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

import preprocessamento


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

    serie_target = df.iloc[:, target_column].loc[mascara_validas].reset_index(drop=True)
    eh_nulo_target = serie_target.map(preprocessamento._eh_nulo)
    if eh_nulo_target.any():
        qtd_nulos = int(eh_nulo_target.sum())
        nome_target = colunas_info[target_column]["nome"]
        avisos.append(
            f"Coluna Target '{nome_target}': {qtd_nulos} linha(s) descartada(s) por conter valor nulo."
        )
        df_atributos = df_atributos.loc[~eh_nulo_target].reset_index(drop=True)
        serie_target = serie_target.loc[~eh_nulo_target].reset_index(drop=True)

    if df_atributos.empty:
        raise ValueError("Nenhum dado válido foi encontrado para classificação.")

    classes_originais = [
        valor.strip() if isinstance(valor, str) else valor
        for valor in serie_target.tolist()
    ]
    info_por_indice = {item["indice"]: item for item in colunas_info}
    encodings_aplicados = {
        info_por_indice[idx]["nome"]: estrategia
        for idx, estrategia in encodings_resolvidos.items()
    }

    return (
        df_atributos,
        classes_originais,
        colunas_info,
        encodings_resolvidos,
        encodings_aplicados,
        avisos,
    )


def ler_arquivo(arquivo, target_column=None):
    df_atributos, classes_originais, *_ = preparar_dataset(arquivo, target_column)
    return df_atributos.values, classes_originais


def executar(
    arquivo,
    test_size=0.2,
    modelo=None,
    configuracoes=None,
    target_column=None,
    encodings=None,
):
    if modelo not in (None, "svc", "random_forest"):
        raise ValueError("Modelo inválido para classificação.")

    (
        df_atributos,
        classes_originais,
        colunas_info,
        encodings_resolvidos,
        encodings_aplicados,
        avisos,
    ) = preparar_dataset(arquivo, target_column, encodings)

    classes = sorted(set(classes_originais), key=str)
    contagem_classes = Counter(classes_originais)
    classes_invalidas = [classe for classe in classes if contagem_classes[classe] < 2]
    if classes_invalidas:
        raise ValueError(
            "Cada classe precisa de pelo menos duas amostras. Classes insuficientes: "
            + ", ".join(map(str, classes_invalidas))
        )
    if len(df_atributos) < 4:
        raise ValueError("A classificação exige pelo menos quatro amostras válidas.")

    if test_size < len(classes) / len(df_atributos):
        test_size = len(classes) / len(df_atributos)

    classe_para_numero = {classe: indice for indice, classe in enumerate(classes)}
    y = np.array([classe_para_numero[classe] for classe in classes_originais])

    x_treino, x_teste, y_treino, y_teste = train_test_split(
        df_atributos,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y,
    )

    col_num, col_oh, col_ord = preprocessamento.agrupar_colunas_por_encoding(
        colunas_info, encodings_resolvidos
    )

    modelos = {}
    configuracoes = configuracoes or {}

    if modelo in (None, "svc"):
        parametros_svc = configuracoes.get("svc", {})
        prep_svc = preprocessamento.montar_preprocessador(
            col_num, col_oh, col_ord, escalar_numericas=True
        )
        pipeline_svc = Pipeline([("prep", prep_svc), ("modelo", SVC(**parametros_svc))])
        pipeline_svc.fit(x_treino, y_treino)
        svc_pred = pipeline_svc.predict(x_teste)
        modelos["svc"] = metricas(y_teste, svc_pred)

    if modelo in (None, "random_forest"):
        parametros_rf = configuracoes.get(
            "random_forest_classificacao",
            configuracoes.get("random_forest", {}),
        )
        prep_rf = preprocessamento.montar_preprocessador(
            col_num, col_oh, col_ord, escalar_numericas=False
        )
        pipeline_rf = Pipeline(
            [("prep", prep_rf), ("modelo", RandomForestClassifier(**parametros_rf))]
        )
        pipeline_rf.fit(x_treino, y_treino)
        rf_pred = pipeline_rf.predict(x_teste)
        modelos["random_forest"] = metricas(y_teste, rf_pred)

    return {
        "modelos": modelos,
        "encodings_aplicados": encodings_aplicados,
        "avisos": avisos,
    }


def metricas(y_teste, y_pred):
    cm = me.confusion_matrix(y_teste, y_pred).tolist()
    return {
        "matriz_confusao": cm,
        "acuracia": round(me.accuracy_score(y_teste, y_pred), 4),
        "precisao": round(me.precision_score(y_teste, y_pred, average="macro", zero_division=0), 4),
        "recall": round(me.recall_score(y_teste, y_pred, average="macro", zero_division=0), 4),
        "f1": round(me.f1_score(y_teste, y_pred, average="macro", zero_division=0), 4),
    }
