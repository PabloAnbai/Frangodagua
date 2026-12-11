import io

import pandas as pd
import pytest

import ml_clas_sk
import ml_reg_sk
import preprocessamento
from app import app
from werkzeug.datastructures import FileStorage


def csv_file(text, name="dados.csv"):
    return FileStorage(
        stream=io.BytesIO(text.encode("latin1")),
        filename=name,
    )


def teste_csv_latin1_com_cabecalho_e_classificacao():
    linhas = ["area,perimetro,classe"]
    for indice in range(20):
        classe = "acao" if indice % 2 == 0 else "opcao"
        linhas.append(f"{indice},{indice * 2},{classe}")

    resultado = ml_clas_sk.executar(csv_file("\n".join(linhas)), 0.2)

    assert "svc" in resultado["modelos"]
    assert "random_forest" in resultado["modelos"]
    assert 0 <= resultado["modelos"]["svc"]["acuracia"] <= 1


def teste_classificacao_usa_target_selecionado():
    linhas = ["area,classe,perimetro"]
    for indice in range(20):
        classe = "acao" if indice % 2 == 0 else "opcao"
        linhas.append(f"{indice},{classe},{indice * 2}")

    atributos, classes = ml_clas_sk.ler_arquivo(
        csv_file("\n".join(linhas)), target_column=1
    )

    assert atributos.shape == (20, 2)
    assert atributos[0].tolist() == [0, 0]
    assert classes[0] == "acao"
    assert classes[1] == "opcao"


def teste_classificacao_rejeita_classe_com_poucas_amostras():
    linhas = ["area,classe"]
    for indice in range(12):
        classe = "A" if indice < 6 else "B"
        linhas.append(f"{indice},{classe}")
    linhas[-1] = "11,C"

    try:
        ml_clas_sk.executar(csv_file("\n".join(linhas)), 0.2)
        assert False, "Esperava ValueError para classe insuficiente"
    except ValueError as erro:
        assert "C" in str(erro)


def teste_regressao_retorna_metricas():
    linhas = ["area,valor"]
    for indice in range(20):
        linhas.append(f"{indice},{indice * 3 + 1}")

    resultado = ml_reg_sk.executar(csv_file("\n".join(linhas)), 0.2)

    assert "mlp" in resultado["modelos"]
    assert "random_forest" in resultado["modelos"]
    assert set(resultado["modelos"]["mlp"]) == {"mae", "mse", "rmse", "r2"}


def teste_regressao_usa_target_selecionado():
    linhas = ["valor,area,perimetro"]
    for indice in range(20):
        linhas.append(f"{indice * 3 + 1},{indice},{indice * 2}")

    atributos, target = ml_reg_sk.ler_arquivo(
        csv_file("\n".join(linhas)), target_column=0
    )

    assert atributos.shape == (20, 2)
    assert atributos[0].tolist() == [0, 0]
    assert target[0] == 1


def csv_regressao(total=30):
    linhas = ["x1,x2,x3,valor"]
    for indice in range(total):
        x1 = indice * 1.0
        x2 = (indice % 5) * 0.5
        x3 = (indice * 0.3) + 1.0
        valor = 2.5 * x1 - 1.2 * x2 + 0.8 * x3 + 4.0
        linhas.append(f"{x1},{x2},{x3},{valor:.4f}")
    return csv_file("\n".join(linhas))


def teste_regressao_executar_todos_retorna_todos_os_modelos():
    resultado = ml_reg_sk.executar(csv_regressao(), 0.2, modelo=None)

    assert set(resultado["modelos"]) == set(ml_reg_sk.MODELOS_REGRESSAO)
    for metricas in resultado["modelos"].values():
        assert set(metricas) == {"mae", "mse", "rmse", "r2"}
        assert metricas["mae"] >= 0
        assert metricas["mse"] >= 0
        assert metricas["rmse"] >= 0
        assert isinstance(metricas["r2"], float)


@pytest.mark.parametrize("modelo", ml_reg_sk.MODELOS_REGRESSAO)
def teste_regressao_executa_cada_modelo_individualmente(modelo):
    resultado = ml_reg_sk.executar(csv_regressao(), 0.2, modelo=modelo)

    assert list(resultado["modelos"]) == [modelo]
    assert set(resultado["modelos"][modelo]) == {"mae", "mse", "rmse", "r2"}


def teste_regressao_executa_novos_modelos_com_configuracoes():
    configuracoes = {
        "lasso": {"alpha": 0.05, "max_iter": 2000, "random_state": 42},
        "elastic_net": {"alpha": 0.05, "l1_ratio": 0.4, "max_iter": 2000, "random_state": 42},
        "ridge": {"alpha": 0.5, "solver": "auto", "random_state": 42},
        "svr_linear": {"C": 2.0, "epsilon": 0.05},
        "svr_rbf": {"C": 2.0, "epsilon": 0.05, "gamma": "scale"},
        "gradient_boosting": {"n_estimators": 20, "learning_rate": 0.1, "max_depth": 2, "random_state": 42},
        "extra_trees": {"n_estimators": 20, "random_state": 42},
    }

    for modelo in configuracoes:
        resultado = ml_reg_sk.executar(
            csv_regressao(),
            0.2,
            modelo=modelo,
            configuracoes=configuracoes,
        )
        assert list(resultado["modelos"]) == [modelo]
        assert set(resultado["modelos"][modelo]) == {"mae", "mse", "rmse", "r2"}


def teste_regressao_svr_forca_kernel_correto(monkeypatch):
    kernels_usados = []
    svr_original = ml_reg_sk.SVR

    class SVREspiao(svr_original):
        def __init__(self, **kwargs):
            kernels_usados.append((kwargs.get("kernel"), kwargs.get("C")))
            super().__init__(**kwargs)

    monkeypatch.setattr(ml_reg_sk, "SVR", SVREspiao)
    configuracoes = {
        "svr_linear": {"kernel": "rbf", "C": 2.0},
        "svr_rbf": {"kernel": "linear", "C": 3.0},
    }

    ml_reg_sk.executar(csv_regressao(), 0.2, modelo="svr_linear", configuracoes=configuracoes)
    ml_reg_sk.executar(csv_regressao(), 0.2, modelo="svr_rbf", configuracoes=configuracoes)

    assert kernels_usados == [("linear", 2.0), ("rbf", 3.0)]
    assert configuracoes["svr_linear"]["kernel"] == "rbf"
    assert configuracoes["svr_rbf"]["kernel"] == "linear"


@pytest.mark.parametrize("modelo_invalido", ["modelo_invalido", "svc"])
def teste_regressao_rejeita_modelo_invalido(modelo_invalido):
    with pytest.raises(ValueError, match="Modelo inválido para regressão"):
        ml_reg_sk.executar(csv_regressao(), 0.2, modelo=modelo_invalido)


def teste_carregar_dataframe_csv_latin1_e_ponto_e_virgula():
    conteudo = "região;preço;classe\nNorte;10.5;A\nSul;20.0;B\n"
    arquivo = csv_file(conteudo, name="vendas.csv")

    df = preprocessamento.carregar_dataframe(arquivo)

    assert df.shape == (3, 3)
    assert df.iloc[0, 0] == "região"
    assert df.iloc[1, 1] == "10.5"


def teste_carregar_dataframe_xlsx():
    buffer = io.BytesIO()
    pd.DataFrame({"area": [10, 20], "valor": [100, 200]}).to_excel(
        buffer, index=False
    )
    buffer.seek(0)
    arquivo = FileStorage(stream=buffer, filename="dados.xlsx")

    df = preprocessamento.carregar_dataframe(arquivo)

    assert df.shape == (3, 2)
    assert df.iloc[0].tolist() == ["area", "valor"]


def teste_carregar_dataframe_vazio_levanta_erro():
    with pytest.raises(ValueError, match="não contém colunas"):
        preprocessamento.carregar_dataframe(csv_file(""))


def teste_detectar_cabecalho_com_cabecalho_textual():
    conteudo = "area,perimetro,classe\n10,20,A\n15,30,B\n"
    df_bruto = preprocessamento.carregar_dataframe(csv_file(conteudo))

    df_dados, tem_cabecalho = preprocessamento.detectar_cabecalho(df_bruto)

    assert tem_cabecalho is True
    assert list(df_dados.columns) == ["area", "perimetro", "classe"]
    assert len(df_dados) == 2

    info = preprocessamento.inspecionar_colunas(df_dados)
    assert info[0]["tipo"] == "numerica"
    assert info[0]["nao_numericos"] == {"quantidade": 0, "exemplos": []}
    assert info[1]["tipo"] == "numerica"
    assert info[2]["tipo"] == "binaria"


def teste_detectar_cabecalho_sem_cabecalho_numerico():
    conteudo = "10,20,1\n15,30,0\n20,40,1\n"
    df_bruto = preprocessamento.carregar_dataframe(csv_file(conteudo))

    df_dados, tem_cabecalho = preprocessamento.detectar_cabecalho(df_bruto)

    assert tem_cabecalho is False
    assert list(df_dados.columns) == ["Coluna 1", "Coluna 2", "Coluna 3"]
    assert len(df_dados) == 3


def teste_detectar_cabecalho_categorico_com_e_sem_cabecalho():
    com_cabecalho = pd.DataFrame(
        [
            ["cor", "tamanho", "classe"],
            ["azul", "P", "sim"],
            ["verde", "M", "nao"],
            ["azul", "P", "sim"],
        ]
    )
    df_com, tem_com = preprocessamento.detectar_cabecalho(com_cabecalho)
    assert tem_com is True
    assert list(df_com.columns) == ["cor", "tamanho", "classe"]
    assert len(df_com) == 3

    sem_cabecalho = pd.DataFrame(
        [
            ["azul", "P", "sim"],
            ["verde", "M", "nao"],
            ["azul", "P", "sim"],
        ]
    )
    df_sem, tem_sem = preprocessamento.detectar_cabecalho(sem_cabecalho)
    assert tem_sem is False
    assert list(df_sem.columns) == ["Coluna 1", "Coluna 2", "Coluna 3"]
    assert len(df_sem) == 3


def teste_inspecionar_colunas_classifica_todos_os_tipos():
    df = pd.DataFrame(
        {
            "idade": [20, 25, 30, 35, 40, 45, 50, 55, 60, None],
            "renda": ["1000", "2000", "N/A", "4000", "5000", "6000", "7000", "8000", "erro", "10000"],
            "ativo": ["sim", "nao", "sim", "nao", "sim", "nao", "sim", "nao", "sim", "nao"],
            "cidade": ["SP", "RJ", "MG", "SP", "RJ", "MG", "SP", "RJ", "MG", "SP"],
            "cliente_id": [f"CLI-{i}" for i in range(10)],
        }
    )

    info = preprocessamento.inspecionar_colunas(df)
    por_nome = {item["nome"]: item for item in info}

    assert por_nome["idade"]["indice"] == 0
    assert por_nome["idade"]["tipo"] == "numerica"
    assert por_nome["idade"]["n_nulos"] == 1
    assert por_nome["idade"]["n_unicos"] == 9
    assert por_nome["idade"]["nao_numericos"] == {"quantidade": 0, "exemplos": []}
    assert por_nome["idade"]["encoding_sugerido"] == "numerico"

    assert por_nome["renda"]["tipo"] == "numerica_com_sujeira"
    assert por_nome["renda"]["nao_numericos"] == {
        "quantidade": 2,
        "exemplos": ["N/A", "erro"],
    }
    assert por_nome["renda"]["encoding_sugerido"] == "numerico"

    assert por_nome["ativo"]["tipo"] == "binaria"
    assert por_nome["ativo"]["n_unicos"] == 2
    assert por_nome["ativo"]["nao_numericos"]["quantidade"] == 10
    assert por_nome["ativo"]["nao_numericos"]["exemplos"] == ["sim", "nao"]
    assert por_nome["ativo"]["encoding_sugerido"] == "onehot"

    assert por_nome["cidade"]["tipo"] == "nominal"
    assert por_nome["cidade"]["n_unicos"] == 3
    assert por_nome["cidade"]["encoding_sugerido"] == "onehot"

    assert por_nome["cliente_id"]["tipo"] == "texto"
    assert por_nome["cliente_id"]["n_unicos"] == 10
    assert por_nome["cliente_id"]["encoding_sugerido"] == "ignorar"


def teste_inspecionar_colunas_respeita_max_exemplos():
    df = pd.DataFrame(
        {
            "obs": ["a", "b", "a", "c", "d", "e", "f"],
        }
    )

    info = preprocessamento.inspecionar_colunas(df, max_exemplos=3)

    assert info[0]["nao_numericos"] == {
        "quantidade": 7,
        "exemplos": ["a", "b", "c"],
    }


def teste_inspecionar_colunas_identifica_coluna_inteira_vazia():
    df = pd.DataFrame(
        {
            "idade": [10, 20, None, 40],
            "vazia": [None, "", "   ", float("nan")],
        }
    )

    info = preprocessamento.inspecionar_colunas(df)

    assert info[0]["tipo"] == "numerica"
    assert info[0]["n_nulos"] == 1
    assert info[0]["nao_numericos"] == {"quantidade": 0, "exemplos": []}

    assert info[1]["tipo"] == "vazia"
    assert info[1]["n_nulos"] == 4
    assert info[1]["n_unicos"] == 0
    assert info[1]["encoding_sugerido"] == "ignorar"


def teste_resolver_encodings_auto_sobrescrita_e_validacoes():
    df = pd.DataFrame(
        {
            "idade": [20, 25, 30, 35, 40, 45],
            "cidade": ["SP", "RJ", "MG", "SP", "RJ", "MG"],
            "vazia": [None, None, None, None, None, None],
            "classe": ["A", "B", "A", "B", "A", "B"],
        }
    )
    info = preprocessamento.inspecionar_colunas(df)

    # Sem sobrescrita -> usa sugestões automáticas
    resolvidos = preprocessamento.resolver_encodings(info, [0, 1, 2])
    assert resolvidos == {0: "numerico", 1: "onehot", 2: "ignorar"}

    # Sobrescrita manual (incluindo chave string)
    resolvidos_custom = preprocessamento.resolver_encodings(
        info, [0, 1, 2], {"1": "ordinal", 0: "auto"}
    )
    assert resolvidos_custom == {0: "numerico", 1: "ordinal", 2: "ignorar"}

    # Estratégia inválida
    with pytest.raises(ValueError, match="Estratégia de encoding inválida"):
        preprocessamento.resolver_encodings(info, [0, 1, 2], {1: "inexistente"})

    # Todas ignoradas
    with pytest.raises(ValueError, match="pelo menos uma coluna"):
        preprocessamento.resolver_encodings(
            info, [0, 1, 2], {0: "ignorar", 1: "ignorar", 2: "ignorar"}
        )

    # Coluna inteira vazia não pode usar encoding diferente de ignorar
    with pytest.raises(ValueError, match="completamente vazia"):
        preprocessamento.resolver_encodings(info, [0, 1, 2], {2: "numerico"})


def teste_preparar_atributos_trata_sujeira_com_aviso_e_preserva_nulos():
    df = pd.DataFrame(
        {
            "renda": ["100", "200", "erro", None, "500"],
            "cor": ["azul", "verde", "azul", None, "verde"],
            "vazia": [None, None, None, None, None],
        }
    )
    info = preprocessamento.inspecionar_colunas(df)
    resolvidos = preprocessamento.resolver_encodings(info, [0, 1, 2])

    x_prep, mascara, avisos = preprocessamento.preparar_atributos(df, info, resolvidos)

    assert list(x_prep.columns) == ["renda", "cor"]
    assert mascara.tolist() == [True, True, False, True, True]
    assert len(x_prep) == 4
    assert pd.isna(x_prep.loc[2, "renda"])
    assert pd.isna(x_prep.loc[2, "cor"])
    assert len(avisos) == 1
    assert "renda" in avisos[0]
    assert "'erro'" in avisos[0]

    # Se todas as linhas tiverem sujeira na coluna numérica -> ValueError detalhado
    df_tudo_sujo = pd.DataFrame({"renda": ["abc", "def"]})
    info_sujo = preprocessamento.inspecionar_colunas(df_tudo_sujo)
    with pytest.raises(ValueError, match="renda.*'abc'.*'def'"):
        preprocessamento.preparar_atributos(df_tudo_sujo, info_sujo, {0: "numerico"})


def teste_montar_preprocessador_onehot_ordinal_numerico_e_categoria_inedita():
    df_treino = pd.DataFrame(
        {
            "valor": [10.0, 20.0, None, 40.0],
            "ativo": ["sim", "nao", "sim", None],
            "cor": ["azul", "verde", "vermelho", "azul"],
            "nivel": ["baixo", "medio", "alto", "baixo"],
        }
    )
    df_teste = pd.DataFrame(
        {
            "valor": [30.0, None],
            "ativo": ["nao", "sim"],
            "cor": ["amarelo", "azul"],  # "amarelo" é inédita no teste
            "nivel": ["extremo", "medio"],  # "extremo" é inédita no teste
        }
    )

    prep_escalado = preprocessamento.montar_preprocessador(
        colunas_numericas=["valor"],
        colunas_onehot=["ativo", "cor"],
        colunas_ordinal=["nivel"],
        escalar_numericas=True,
    )
    x_tr = prep_escalado.fit_transform(df_treino)
    x_te = prep_escalado.transform(df_teste)

    # 1 numérica + 1 binária (drop='if_binary') + 3 nominal ('azul','verde','vermelho') + 1 ordinal = 6
    assert x_tr.shape == (4, 6)
    assert x_te.shape == (2, 6)
    assert not pd.isna(x_tr).any()
    assert not pd.isna(x_te).any()
    # Categoria inédita no ordinal recebe -1
    assert x_te[0, -1] == -1.0

    prep_sem_escala = preprocessamento.montar_preprocessador(
        colunas_numericas=["valor"],
        colunas_onehot=["ativo"],
        colunas_ordinal=[],
        escalar_numericas=False,
    )
    x_tr_raw = prep_sem_escala.fit_transform(df_treino)
    # Sem escala: valores numéricos preservados (10, 20, mediana=20, 40)
    assert x_tr_raw[:, 0].tolist() == [10.0, 20.0, 20.0, 40.0]


def teste_classificacao_dataset_misto_com_encodings_auto_e_custom():
    linhas = ["idade,ativo,cidade,cliente_id,vazia,classe"]
    cidades = ["SP", "RJ", "MG"]
    for i in range(24):
        ativo = "sim" if i % 2 == 0 else "nao"
        cidade = cidades[i % 3]
        classe = "A" if i % 2 == 0 else "B"
        linhas.append(f"{20 + i},{ativo},{cidade},CLI-{i},,{classe}")
    conteudo = "\n".join(linhas)

    res_auto = ml_clas_sk.executar(csv_file(conteudo), test_size=0.25)
    assert set(res_auto["modelos"]) == {"svc", "random_forest"}
    assert res_auto["encodings_aplicados"] == {
        "idade": "numerico",
        "ativo": "onehot",
        "cidade": "onehot",
        "cliente_id": "ignorar",
        "vazia": "ignorar",
    }
    assert res_auto["avisos"] == []

    res_custom = ml_clas_sk.executar(
        csv_file(conteudo),
        test_size=0.25,
        encodings={1: "ordinal", 2: "ignorar"},
    )
    assert res_custom["encodings_aplicados"]["ativo"] == "ordinal"
    assert res_custom["encodings_aplicados"]["cidade"] == "ignorar"
    assert 0 <= res_custom["modelos"]["svc"]["acuracia"] <= 1


def teste_classificacao_com_sujeira_numerica_gera_aviso():
    linhas = ["area,cor,classe"]
    for i in range(20):
        area = "invalido" if i == 3 else str(10 + i)
        cor = "azul" if i % 2 == 0 else "verde"
        classe = "A" if i % 2 == 0 else "B"
        linhas.append(f"{area},{cor},{classe}")

    res = ml_clas_sk.executar(csv_file("\n".join(linhas)), test_size=0.2)

    assert "svc" in res["modelos"]
    assert len(res["avisos"]) == 1
    assert "area" in res["avisos"][0]
    assert "'invalido'" in res["avisos"][0]


def teste_regressao_dataset_misto_com_encodings():
    linhas = ["area,bairro,ativo,valor"]
    bairros = ["centro", "sul", "norte"]
    for i in range(30):
        bairro = bairros[i % 3]
        ativo = "sim" if i % 2 == 0 else "nao"
        bonus = {"centro": 10.0, "sul": 5.0, "norte": 0.0}[bairro]
        valor = 2.0 * i + bonus + (3.0 if ativo == "sim" else 0.0)
        linhas.append(f"{i},{bairro},{ativo},{valor:.2f}")
    conteudo = "\n".join(linhas)

    res_ridge = ml_reg_sk.executar(csv_file(conteudo), test_size=0.2, modelo="ridge")
    assert list(res_ridge["modelos"]) == ["ridge"]
    assert res_ridge["encodings_aplicados"] == {
        "area": "numerico",
        "bairro": "onehot",
        "ativo": "onehot",
    }
    assert res_ridge["avisos"] == []

    res_rf = ml_reg_sk.executar(
        csv_file(conteudo),
        test_size=0.2,
        modelo="random_forest",
        encodings={1: "ordinal"},
    )
    assert res_rf["encodings_aplicados"]["bairro"] == "ordinal"
    assert set(res_rf["modelos"]["random_forest"]) == {"mae", "mse", "rmse", "r2"}


def teste_regressao_rejeita_target_nao_numerico_com_exemplos():
    linhas = [
        "area,perimetro,faixa",
        "10,20,baixo",
        "15,30,medio",
        "20,40,alto",
        "25,50,baixo",
    ]

    with pytest.raises(ValueError, match="Target.*faixa.*'baixo'.*'medio'.*'alto'"):
        ml_reg_sk.executar(csv_file("\n".join(linhas)), test_size=0.2, modelo="ridge")


def teste_classificacao_e_regressao_suportam_categoria_inedita_no_teste():
    # Categoria "rara" aparece apenas em 1 amostra que cai no conjunto de teste
    # (random_state=42 com 20 amostras e test_size=0.25 coloca índice 1 no teste)
    linhas_clas = ["area,cor,classe"]
    linhas_reg = ["area,cor,valor"]
    for i in range(20):
        cor = "rara" if i == 1 else ("azul" if i % 2 == 0 else "verde")
        classe = "A" if i % 2 == 0 else "B"
        linhas_clas.append(f"{10 + i},{cor},{classe}")
        linhas_reg.append(f"{10 + i},{cor},{2.0 * i + 5.0}")

    res_clas = ml_clas_sk.executar(
        csv_file("\n".join(linhas_clas)), test_size=0.25, modelo="svc"
    )
    assert "svc" in res_clas["modelos"]

    res_reg = ml_reg_sk.executar(
        csv_file("\n".join(linhas_reg)), test_size=0.25, modelo="ridge"
    )
    assert "ridge" in res_reg["modelos"]


def teste_datasets_numericos_sem_cabecalho_continuam_funcionando():
    linhas_clas = [f"{i},{i * 2},{'A' if i % 2 == 0 else 'B'}" for i in range(16)]
    res_clas = ml_clas_sk.executar(
        csv_file("\n".join(linhas_clas)), test_size=0.25, modelo="random_forest"
    )
    assert res_clas["encodings_aplicados"] == {
        "Coluna 1": "numerico",
        "Coluna 2": "numerico",
    }
    assert 0 <= res_clas["modelos"]["random_forest"]["acuracia"] <= 1

    linhas_reg = [f"{i},{i * 2},{i * 3 + 1}" for i in range(16)]
    res_reg = ml_reg_sk.executar(
        csv_file("\n".join(linhas_reg)), test_size=0.25, modelo="ridge"
    )
    assert res_reg["encodings_aplicados"] == {
        "Coluna 1": "numerico",
        "Coluna 2": "numerico",
    }
    assert set(res_reg["modelos"]["ridge"]) == {"mae", "mse", "rmse", "r2"}
