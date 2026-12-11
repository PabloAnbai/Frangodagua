import io
import math

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


ENCODINGS_CSV = ("utf-8-sig", "cp1252", "iso-8859-1", "latin1")
LIMIAR_NUMERICA_COM_SUJEIRA = 0.70
MAX_CATEGORIAS_NOMINAL = 30
MAX_RAZAO_NOMINAL = 0.50

ENCODINGS_PERMITIDOS = ("auto", "numerico", "onehot", "ordinal", "ignorar")

ENCODING_SUGERIDO_POR_TIPO = {
    "numerica": "numerico",
    "numerica_com_sujeira": "numerico",
    "binaria": "onehot",
    "nominal": "onehot",
    "texto": "ignorar",
    "vazia": "ignorar",
}


def ler_csv(dados):
    if not dados or not dados.strip():
        return pd.DataFrame()
    for encoding in ENCODINGS_CSV:
        try:
            return pd.read_csv(
                io.BytesIO(dados),
                header=None,
                sep=None,
                engine="python",
                encoding=encoding,
            )
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    raise ValueError("Não foi possível identificar a codificação do arquivo CSV.")


def carregar_dataframe(arquivo):
    if hasattr(arquivo, "read"):
        nome = getattr(arquivo, "filename", "") or ""
        if hasattr(arquivo, "seek"):
            arquivo.seek(0)
        if nome.lower().endswith(".xlsx"):
            df = pd.read_excel(arquivo, header=None)
        else:
            dados = arquivo.read()
            if isinstance(dados, str):
                dados = dados.encode("utf-8")
            df = ler_csv(dados)
    else:
        caminho = str(arquivo)
        if caminho.lower().endswith(".xlsx"):
            df = pd.read_excel(arquivo, header=None)
        else:
            with open(arquivo, "rb") as entrada:
                df = ler_csv(entrada.read())

    if df.empty or len(df.columns) == 0:
        raise ValueError("O arquivo não contém colunas de dados.")

    return df


def _eh_nulo(valor):
    if valor is None:
        return True
    if isinstance(valor, str):
        return valor.strip() == ""
    try:
        return bool(pd.isna(valor))
    except (TypeError, ValueError):
        return False


def _eh_valor_numerico(valor):
    if _eh_nulo(valor) or isinstance(valor, (bool, np.bool_)):
        return False
    if isinstance(valor, (int, float, np.number)):
        return math.isfinite(float(valor))
    if isinstance(valor, str):
        texto = valor.strip()
        if not texto:
            return False
        convertido = pd.to_numeric(texto, errors="coerce")
        if pd.isna(convertido):
            return False
        return math.isfinite(float(convertido))
    return False


def detectar_cabecalho(df):
    """Detecta se a linha 0 representa nomes de colunas ou dados.

    Retorna uma tupla ``(df_dados, tem_cabecalho)``.
    """
    n_colunas = len(df.columns)
    if df.empty:
        return df.copy(), False

    if len(df) < 2:
        resultado = df.copy().reset_index(drop=True)
        resultado.columns = [f"Coluna {idx + 1}" for idx in range(n_colunas)]
        return resultado, False

    primeira_linha = df.iloc[0]
    restante = df.iloc[1:]

    textuais_linha0 = 0
    colunas_texto_para_numero = 0

    for idx in range(n_colunas):
        val0 = primeira_linha.iloc[idx]
        if _eh_nulo(val0) or _eh_valor_numerico(val0):
            continue
        textuais_linha0 += 1

        nao_nulos = [v for v in restante.iloc[:, idx] if not _eh_nulo(v)]
        if nao_nulos:
            proporcao_num = sum(1 for v in nao_nulos if _eh_valor_numerico(v)) / len(nao_nulos)
            if proporcao_num >= 0.5:
                colunas_texto_para_numero += 1

    tem_cabecalho = False
    if textuais_linha0 > n_colunas / 2 and colunas_texto_para_numero >= 1:
        tem_cabecalho = True
    elif textuais_linha0 == n_colunas:
        valores_linha0 = [str(v).strip() for v in primeira_linha]
        if len(set(valores_linha0)) == n_colunas:
            algum_repete = False
            for idx, texto0 in enumerate(valores_linha0):
                valores_restante = {
                    str(v).strip()
                    for v in restante.iloc[:, idx]
                    if not _eh_nulo(v)
                }
                if texto0 in valores_restante:
                    algum_repete = True
                    break
            if not algum_repete:
                tem_cabecalho = True

    if tem_cabecalho:
        nomes = []
        contagem = {}
        for idx, valor in enumerate(primeira_linha):
            base = (
                f"Coluna {idx + 1}"
                if _eh_nulo(valor) or not str(valor).strip()
                else str(valor).strip()
            )
            if base in contagem:
                contagem[base] += 1
                nome = f"{base}_{contagem[base]}"
            else:
                contagem[base] = 1
                nome = base
            nomes.append(nome)
        resultado = restante.copy().reset_index(drop=True)
        resultado.columns = nomes
        return resultado, True

    resultado = df.copy().reset_index(drop=True)
    resultado.columns = [f"Coluna {idx + 1}" for idx in range(n_colunas)]
    return resultado, False


def inspecionar_colunas(df, max_exemplos=5):
    """Inspeciona cada coluna de ``df`` e retorna diagnóstico de tipo e sujeira."""
    colunas_info = []

    for indice in range(len(df.columns)):
        nome = str(df.columns[indice])
        serie = df.iloc[:, indice]

        n_nulos = 0
        nao_nulos = []
        for valor in serie:
            if _eh_nulo(valor):
                n_nulos += 1
            else:
                nao_nulos.append(valor)

        n_nao_nulos = len(nao_nulos)
        chaves_unicas = {
            valor.strip() if isinstance(valor, str) else valor
            for valor in nao_nulos
        }
        n_unicos = len(chaves_unicas)

        nao_numericos_lista = []
        exemplos = []
        exemplos_vistos = set()

        for valor in nao_nulos:
            if not _eh_valor_numerico(valor):
                texto = valor.strip() if isinstance(valor, str) else str(valor)
                nao_numericos_lista.append(texto)
                if len(exemplos) < max_exemplos and texto not in exemplos_vistos:
                    exemplos.append(texto)
                    exemplos_vistos.add(texto)

        qtd_nao_numericos = len(nao_numericos_lista)
        qtd_numericos = n_nao_nulos - qtd_nao_numericos

        if n_nao_nulos == 0:
            tipo = "vazia"
        elif qtd_nao_numericos == 0:
            tipo = "numerica"
        elif (qtd_numericos / n_nao_nulos) >= LIMIAR_NUMERICA_COM_SUJEIRA:
            tipo = "numerica_com_sujeira"
        elif n_unicos == 2:
            tipo = "binaria"
        elif n_unicos <= MAX_CATEGORIAS_NOMINAL and (n_unicos / n_nao_nulos) <= MAX_RAZAO_NOMINAL:
            tipo = "nominal"
        else:
            tipo = "texto"

        colunas_info.append(
            {
                "indice": indice,
                "nome": nome,
                "n_nulos": n_nulos,
                "n_unicos": n_unicos,
                "tipo": tipo,
                "nao_numericos": {
                    "quantidade": qtd_nao_numericos,
                    "exemplos": exemplos,
                },
                "encoding_sugerido": ENCODING_SUGERIDO_POR_TIPO[tipo],
            }
        )

    return colunas_info


def resolver_encodings(colunas_info, atributo_indices, encodings_usuario=None):
    """Resolve a estratégia final de encoding para cada coluna de atributo.

    Retorna um dicionário ``{indice: estrategia}`` onde cada estratégia pertence
    a ``("numerico", "onehot", "ordinal", "ignorar")``.
    """
    info_por_indice = {item["indice"]: item for item in colunas_info}
    atributos_set = set(atributo_indices)

    normalizados = {}
    if encodings_usuario is not None:
        if not isinstance(encodings_usuario, dict):
            raise ValueError("As configurações de encoding devem ser um objeto JSON.")
        for chave, estrategia in encodings_usuario.items():
            try:
                indice = int(chave)
            except (TypeError, ValueError) as erro:
                raise ValueError(f"Índice de coluna inválido em encodings: {chave!r}.") from erro
            if indice not in info_por_indice:
                raise ValueError(f"A coluna de índice {indice} não existe no arquivo.")
            if not isinstance(estrategia, str) or estrategia not in ENCODINGS_PERMITIDOS:
                raise ValueError(
                    f"Estratégia de encoding inválida para a coluna '{info_por_indice[indice]['nome']}': "
                    f"{estrategia!r}. Opções válidas: {', '.join(ENCODINGS_PERMITIDOS)}."
                )
            if indice in atributos_set:
                normalizados[indice] = estrategia

    resolvidos = {}
    for indice in atributo_indices:
        info = info_por_indice[indice]
        escolha = normalizados.get(indice, "auto")
        estrategia = info["encoding_sugerido"] if escolha == "auto" else escolha
        if info["tipo"] == "vazia" and estrategia != "ignorar":
            raise ValueError(
                f"A coluna '{info['nome']}' está completamente vazia e precisa ser ignorada."
            )
        resolvidos[indice] = estrategia

    if not any(estrategia != "ignorar" for estrategia in resolvidos.values()):
        raise ValueError(
            "É necessário manter pelo menos uma coluna de atributos (não ignorada) para a análise."
        )

    return resolvidos


def preparar_atributos(df, colunas_info, encodings_resolvidos):
    """Prepara o DataFrame de atributos conforme os encodings resolvidos.

    - Colunas com encoding ``"numerico"`` têm valores convertidos com
      ``pd.to_numeric(..., errors="coerce")``. Linhas com valores sujos
      (não nulos que falharam na conversão) são descartadas com aviso explícito.
      Valores originalmente nulos são preservados para imputação no pipeline.
    - Colunas ``"onehot"`` e ``"ordinal"`` têm valores não nulos normalizados
      como texto (``str``) e nulos como ``np.nan``.
    - Colunas ``"ignorar"`` são omitidas.

    Retorna ``(df_atributos, mascara_validas, avisos)``.
    """
    info_por_indice = {item["indice"]: item for item in colunas_info}
    avisos = []
    mascara_validas = pd.Series(True, index=df.index, dtype=bool)
    colunas_preparadas = {}
    detalhes_sujeira = []

    for indice, estrategia in encodings_resolvidos.items():
        if estrategia == "ignorar":
            continue

        info = info_por_indice[indice]
        nome = info["nome"]
        serie = df.iloc[:, indice]

        if estrategia == "numerico":
            eh_nulo_original = serie.map(_eh_nulo)
            convertida = pd.to_numeric(
                serie.where(~eh_nulo_original, np.nan), errors="coerce"
            )
            # Infinito também é tratado como inválido
            convertida = convertida.replace([np.inf, -np.inf], np.nan)
            eh_sujeira = (~eh_nulo_original) & convertida.isna()

            if eh_sujeira.any():
                qtd_sujas = int(eh_sujeira.sum())
                exemplos = []
                vistos = set()
                for valor in serie[eh_sujeira]:
                    texto = valor.strip() if isinstance(valor, str) else str(valor)
                    if texto not in vistos:
                        exemplos.append(texto)
                        vistos.add(texto)
                    if len(exemplos) >= 5:
                        break
                exemplos_fmt = ", ".join(repr(e) for e in exemplos)
                detalhes_sujeira.append((nome, qtd_sujas, exemplos_fmt))
                avisos.append(
                    f"Coluna '{nome}': {qtd_sujas} linha(s) descartada(s) por conter "
                    f"valores não numéricos (exemplos: {exemplos_fmt})."
                )
                mascara_validas &= ~eh_sujeira

            colunas_preparadas[nome] = convertida
        else:
            normalizada = serie.map(
                lambda v: np.nan if _eh_nulo(v) else (v.strip() if isinstance(v, str) else str(v))
            )
            colunas_preparadas[nome] = normalizada

    if not mascara_validas.any():
        if detalhes_sujeira:
            resumo = "; ".join(
                f"coluna '{nome}' (exemplos: {exemplos_fmt})"
                for nome, _, exemplos_fmt in detalhes_sujeira
            )
            raise ValueError(
                f"Nenhuma linha válida restou após validar as colunas numéricas: {resumo}."
            )
        raise ValueError("Nenhuma linha válida foi encontrada nos atributos.")

    df_atributos = pd.DataFrame(colunas_preparadas, index=df.index).loc[mascara_validas].reset_index(drop=True)
    return df_atributos, mascara_validas, avisos


def montar_preprocessador(
    colunas_numericas,
    colunas_onehot,
    colunas_ordinal,
    escalar_numericas=True,
):
    """Monta o ``ColumnTransformer`` com imputação, escala e encoders."""
    transformers = []

    if colunas_numericas:
        etapas_num = [("imputer", SimpleImputer(strategy="median"))]
        if escalar_numericas:
            etapas_num.append(("scaler", StandardScaler()))
        transformers.append(("numerico", Pipeline(etapas_num), list(colunas_numericas)))

    if colunas_onehot:
        etapas_oh = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
        transformers.append(("onehot", Pipeline(etapas_oh), list(colunas_onehot)))

    if colunas_ordinal:
        etapas_ord = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
        transformers.append(("ordinal", Pipeline(etapas_ord), list(colunas_ordinal)))

    if not transformers:
        raise ValueError(
            "É necessário informar pelo menos uma coluna de atributo para montar o preprocessador."
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def agrupar_colunas_por_encoding(colunas_info, encodings_resolvidos):
    """Separa os nomes das colunas ativas em listas ``(numericas, onehot, ordinal)``."""
    info_por_indice = {item["indice"]: item for item in colunas_info}
    colunas_numericas = []
    colunas_onehot = []
    colunas_ordinal = []

    for indice, estrategia in encodings_resolvidos.items():
        nome = info_por_indice[indice]["nome"]
        if estrategia == "numerico":
            colunas_numericas.append(nome)
        elif estrategia == "onehot":
            colunas_onehot.append(nome)
        elif estrategia == "ordinal":
            colunas_ordinal.append(nome)

    return colunas_numericas, colunas_onehot, colunas_ordinal


