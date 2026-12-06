import io

import pytest

import ml_clas_sk
import ml_reg_sk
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

    class SVREspiao:
        def __init__(self, **kwargs):
            kernels_usados.append((kwargs.get("kernel"), kwargs.get("C")))
            self._modelo = svr_original(**kwargs)

        def fit(self, x, y):
            return self._modelo.fit(x, y)

        def predict(self, x):
            return self._modelo.predict(x)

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
