import io
import json

import pandas as pd
import pytest

import app as app_module
import ml_reg_sk
from app import app
from google.genai import errors as genai_errors


def client():
    app.config.update(TESTING=True)
    return app.test_client()


def teste_servidor_retorna_frontend():
    response = client().get("/")

    assert response.status_code == 200
    assert b"Painel de Avaliacao" in response.data or b"Painel de Avalia" in response.data
    assert b"Assistente de IA" in response.data
    assert b"assistant-question" in response.data


def teste_arquivos_internos_sao_bloqueados():
    assert client().get("/app.py").status_code == 404
    assert client().get("/ml_clas_sk.py").status_code == 404
    assert client().get("/requirements.txt").status_code == 404


def teste_upload_obrigatorio():
    response = client().post("/api/analisar", data={
        "metodo": "classificacao",
        "test_size": "20",
    })

    assert response.status_code == 400
    assert "Selecione um arquivo" in response.get_json()["erro"]


def teste_metodo_obrigatorio():
    response = client().post("/api/analisar", data={
        "arquivo": (io.BytesIO(b"1,2,A\n3,4,B\n"), "dados.csv"),
        "test_size": "20",
    }, content_type="multipart/form-data")

    assert response.status_code == 400
    assert "Selecione um método" in response.get_json()["erro"]


def teste_extensao_invalida():
    response = client().post("/api/analisar", data={
        "arquivo": (io.BytesIO(b"dados"), "dados.txt"),
        "metodo": "classificacao",
        "test_size": "20",
    }, content_type="multipart/form-data")

    assert response.status_code == 400
    assert "Formato não suportado" in response.get_json()["erro"]


def teste_config_padrao_desmarcado_exige_config():
    response = client().post("/api/analisar", data={
        "arquivo": (io.BytesIO(b"1,2,A\n3,4,A\n5,6,B\n7,8,B\n"), "dados.csv"),
        "metodo": "classificacao",
        "modelo": "svc",
        "padrao": "false",
        "test_size": "20",
    }, content_type="multipart/form-data")

    assert response.status_code == 200


def teste_api_encaminha_coluna_target_selecionada(monkeypatch):
    chamadas = {}

    def executar(arquivo, test_size, modelo, configuracoes, target_column):
        chamadas["target_column"] = target_column
        return {"modelos": {}}

    monkeypatch.setattr("ml_clas_sk.executar", executar)
    response = client().post("/api/analisar", data={
        "arquivo": (io.BytesIO(b"1,A,2\n3,B,4\n"), "dados.csv"),
        "metodo": "classificacao",
        "modelo": "svc",
        "target_column": "1",
        "test_size": "20",
    }, content_type="multipart/form-data")

    assert response.status_code == 200
    assert chamadas["target_column"] == 1


def teste_api_rejeita_coluna_target_invalida():
    response = client().post("/api/analisar", data={
        "arquivo": (io.BytesIO(b"1,A,2\n3,B,4\n"), "dados.csv"),
        "metodo": "classificacao",
        "target_column": "nao-e-um-indice",
        "test_size": "20",
    }, content_type="multipart/form-data")

    assert response.status_code == 400
    assert "coluna Target" in response.get_json()["erro"]


def teste_assistente_valida_pergunta_obrigatoria():
    response = client().post("/api/perguntar", data={"pergunta": "   "})

    assert response.status_code == 400
    assert "Informe uma pergunta" in response.get_json()["erro"]


def teste_assistente_limita_tamanho_da_pergunta():
    response = client().post("/api/perguntar", data={"pergunta": "a" * 2001})

    assert response.status_code == 400
    assert "2000 caracteres" in response.get_json()["erro"]


def teste_assistente_informa_chave_ausente(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    response = client().post("/api/perguntar", data={"pergunta": "Qual modelo devo usar?"})

    assert response.status_code == 400
    assert "GEMINI_API_KEY" in response.get_json()["erro"]


def teste_assistente_moca_gemini_e_envia_apenas_resumo(monkeypatch):
    chamadas = {}

    class ModelosFalsos:
        def generate_content(self, **kwargs):
            chamadas.update(kwargs)
            return type("Resposta", (), {"text": "1. Classificação\n2. SVC\n3. F1"})()

    def cliente_falso(**kwargs):
        chamadas["cliente"] = kwargs
        return type("Cliente", (), {"models": ModelosFalsos()})()

    monkeypatch.setenv("GEMINI_API_KEY", "chave-de-teste")
    monkeypatch.setenv("GEMINI_MODEL", "modelo-de-teste")
    monkeypatch.setattr(app_module.genai, "Client", cliente_falso)
    response = client().post("/api/perguntar", data={
        "pergunta": "Como prever a classe?",
        "arquivo": (io.BytesIO(b"731,classe-a\n842,classe-b\n"), "dados.csv"),
    }, content_type="multipart/form-data")

    assert response.status_code == 200
    assert response.get_json()["resposta"] == "1. Classificação\n2. SVC\n3. F1"
    assert chamadas["cliente"]["api_key"] == "chave-de-teste"
    assert chamadas["model"] == "modelo-de-teste"
    assert "Número de linhas: 2" in chamadas["contents"]
    assert "Número de colunas de atributos: 1" in chamadas["contents"]
    assert "valores distintos na última coluna: 2" in chamadas["contents"]
    assert "texto/categórico" in chamadas["contents"]
    assert "731" not in chamadas["contents"]
    assert "842" not in chamadas["contents"]
    assert "Responda sempre em português" in chamadas["config"].system_instruction


def teste_assistente_usa_modelo_padrao_atual(monkeypatch):
    chamadas = {}

    class ModelosFalsos:
        def generate_content(self, **kwargs):
            chamadas.update(kwargs)
            return type("Resposta", (), {"text": "Resposta de teste"})()

    monkeypatch.setenv("GEMINI_API_KEY", "chave-de-teste")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(
        app_module.genai,
        "Client",
        lambda **kwargs: type("Cliente", (), {"models": ModelosFalsos()})(),
    )
    response = client().post("/api/perguntar", data={"pergunta": "Sugira um modelo."})

    assert response.status_code == 200
    assert chamadas["model"] == "gemini-3.5-flash-lite"


def teste_assistente_trata_limite_de_uso_do_gemini(monkeypatch):
    class ErroLimite(genai_errors.APIError):
        def __init__(self):
            Exception.__init__(self, "limite de uso")
            self.code = 429

    class ModelosFalsos:
        def generate_content(self, **kwargs):
            raise ErroLimite()

    monkeypatch.setenv("GEMINI_API_KEY", "chave-de-teste")
    monkeypatch.setattr(
        app_module.genai,
        "Client",
        lambda **kwargs: type("Cliente", (), {"models": ModelosFalsos()})(),
    )
    response = client().post("/api/perguntar", data={"pergunta": "Sugira um modelo."})

    assert response.status_code == 400
    assert "limite de uso" in response.get_json()["erro"]


def teste_assistente_explica_erro_de_chave_ou_modelo(monkeypatch):
    class ErroSolicitacao(genai_errors.APIError):
        def __init__(self):
            Exception.__init__(self, "erro de configuração")
            self.code = 400

    class ModelosFalsos:
        def generate_content(self, **kwargs):
            raise ErroSolicitacao()

    monkeypatch.setenv("GEMINI_API_KEY", "chave-de-teste")
    monkeypatch.setattr(
        app_module.genai,
        "Client",
        lambda **kwargs: type("Cliente", (), {"models": ModelosFalsos()})(),
    )
    response = client().post("/api/perguntar", data={"pergunta": "Sugira um modelo."})

    assert response.status_code == 400
    assert "GEMINI_MODEL" in response.get_json()["erro"]
    assert "API Gemini" in response.get_json()["erro"]


def teste_assistente_trata_timeout_do_gemini(monkeypatch):
    class ModelosFalsos:
        def generate_content(self, **kwargs):
            raise app_module.httpx.TimeoutException("timeout")

    monkeypatch.setenv("GEMINI_API_KEY", "chave-de-teste")
    monkeypatch.setattr(
        app_module.genai,
        "Client",
        lambda **kwargs: type("Cliente", (), {"models": ModelosFalsos()})(),
    )
    response = client().post("/api/perguntar", data={"pergunta": "Sugira um modelo."})

    assert response.status_code == 400
    assert "tempo limite" in response.get_json()["erro"]


def teste_assistente_trata_falha_de_rede_do_gemini(monkeypatch):
    class ModelosFalsos:
        def generate_content(self, **kwargs):
            raise app_module.httpx.NetworkError("sem conexão")

    monkeypatch.setenv("GEMINI_API_KEY", "chave-de-teste")
    monkeypatch.setattr(
        app_module.genai,
        "Client",
        lambda **kwargs: type("Cliente", (), {"models": ModelosFalsos()})(),
    )
    response = client().post("/api/perguntar", data={"pergunta": "Sugira um modelo."})

    assert response.status_code == 400
    assert "conectar ao Gemini" in response.get_json()["erro"]


def bytes_csv_regressao(total=30):
    linhas = ["x1,x2,x3,valor"]
    for indice in range(total):
        x1 = indice * 1.0
        x2 = (indice % 5) * 0.5
        x3 = (indice * 0.3) + 1.0
        valor = 2.5 * x1 - 1.2 * x2 + 0.8 * x3 + 4.0
        linhas.append(f"{x1},{x2},{x3},{valor:.4f}")
    return "\n".join(linhas).encode("utf-8")


@pytest.mark.parametrize("modelo", ml_reg_sk.MODELOS_REGRESSAO)
@pytest.mark.parametrize("padrao", ["true", "false"])
def teste_api_regressao_aceita_cada_modelo(modelo, padrao):
    response = client().post("/api/analisar", data={
        "arquivo": (io.BytesIO(bytes_csv_regressao()), "dados.csv"),
        "metodo": "regressao",
        "modelo": modelo,
        "padrao": padrao,
        "test_size": "20",
    }, content_type="multipart/form-data")

    assert response.status_code == 200
    dados = response.get_json()
    assert dados["metodo"] == "regressao"
    assert list(dados["modelos"]) == [modelo]
    assert set(dados["modelos"][modelo]) == {"mae", "mse", "rmse", "r2"}


def teste_api_regressao_todos_os_modelos_com_config():
    response = client().post("/api/analisar", data={
        "arquivo": (io.BytesIO(bytes_csv_regressao()), "dados.csv"),
        "metodo": "regressao",
        "padrao": "false",
        "test_size": "20",
    }, content_type="multipart/form-data")

    assert response.status_code == 200
    dados = response.get_json()
    assert set(dados["modelos"]) == set(ml_reg_sk.MODELOS_REGRESSAO)


@pytest.mark.parametrize(
    "modelo",
    [m for m in ml_reg_sk.MODELOS_REGRESSAO if m != "random_forest"],
)
def teste_api_classificacao_rejeita_modelos_de_regressao(modelo):
    response = client().post("/api/analisar", data={
        "arquivo": (io.BytesIO(b"1,2,A\n3,4,A\n5,6,B\n7,8,B\n"), "dados.csv"),
        "metodo": "classificacao",
        "modelo": modelo,
        "test_size": "20",
    }, content_type="multipart/form-data")

    assert response.status_code == 400
    assert "classificação" in response.get_json()["erro"]


@pytest.mark.parametrize("modelo", ["svc", "inexistente"])
def teste_api_regressao_rejeita_svc_e_modelo_invalido(modelo):
    response = client().post("/api/analisar", data={
        "arquivo": (io.BytesIO(bytes_csv_regressao()), "dados.csv"),
        "metodo": "regressao",
        "modelo": modelo,
        "test_size": "20",
    }, content_type="multipart/form-data")

    assert response.status_code == 400


def teste_config_normaliza_parametros_e_carrega_novos_modelos():
    with app.app_context():
        configuracoes = app_module.carregar_configuracoes()

    for secao in (
        "svc",
        "random_forest_classificacao",
        "mlp",
        "random_forest_regressao",
        "lasso",
        "elastic_net",
        "ridge",
        "svr_linear",
        "svr_rbf",
        "gradient_boosting",
        "extra_trees",
    ):
        assert secao in configuracoes

    assert "C" in configuracoes["svr_linear"]
    assert "C" in configuracoes["svr_rbf"]
    normalizado = app_module.normalizar_parametros({
        "c": 2.0,
        "copy_x": True,
        "l1_ratio": 0.5,
    })
    assert normalizado["C"] == 2.0
    assert normalizado["copy_X"] is True
    assert normalizado["l1_ratio"] == 0.5


def teste_assistente_instrucao_menciona_modelos_de_regressao():
    instrucao = app_module.INSTRUCAO_SISTEMA_ASSISTENTE
    for termo in (
        "Lasso",
        "ElasticNet",
        "Ridge",
        "SVR (Linear)",
        "SVR (RBF)",
        "Random Forest",
        "Gradient Boosting",
        "Extra Trees",
        "MLP",
    ):
        assert termo in instrucao


def teste_api_inspecionar_csv_retorna_colunas_e_exemplos():
    conteudo = (
        "idade,renda,ativo,classe\n"
        "20,1000,sim,A\n"
        "25,2000,nao,B\n"
        "30,erro,sim,A\n"
        "35,4000,nao,B\n"
        "40,5000,sim,A\n"
    ).encode("utf-8")

    response = client().post(
        "/api/inspecionar",
        data={"arquivo": (io.BytesIO(conteudo), "dados.csv")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    body = response.get_json()
    assert body["tem_cabecalho"] is True
    assert body["linhas"] == 5
    assert body["target_column"] == 3
    assert len(body["colunas"]) == 4

    por_nome = {c["nome"]: c for c in body["colunas"]}
    assert por_nome["idade"]["tipo"] == "numerica"
    assert por_nome["renda"]["tipo"] == "numerica_com_sujeira"
    assert por_nome["renda"]["nao_numericos"] == {"quantidade": 1, "exemplos": ["erro"]}
    assert por_nome["ativo"]["tipo"] == "binaria"
    assert por_nome["ativo"]["encoding_sugerido"] == "onehot"


def teste_api_inspecionar_xlsx():
    buffer = io.BytesIO()
    pd.DataFrame(
        {"area": [10, 20, 30], "cor": ["azul", "verde", "azul"], "valor": [100, 200, 300]}
    ).to_excel(buffer, index=False)
    buffer.seek(0)

    response = client().post(
        "/api/inspecionar",
        data={"arquivo": (buffer, "dados.xlsx"), "target_column": "2"},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    body = response.get_json()
    assert body["tem_cabecalho"] is True
    assert body["linhas"] == 3
    assert body["target_column"] == 2
    assert [c["nome"] for c in body["colunas"]] == ["area", "cor", "valor"]


def teste_api_analisar_com_encodings_validos_retorna_encodings_aplicados():
    linhas = ["area,cor,classe"]
    for i in range(16):
        cor = "azul" if i % 2 == 0 else "verde"
        classe = "A" if i % 2 == 0 else "B"
        linhas.append(f"{10 + i},{cor},{classe}")
    conteudo = "\n".join(linhas).encode("utf-8")

    response = client().post(
        "/api/analisar",
        data={
            "arquivo": (io.BytesIO(conteudo), "misto.csv"),
            "metodo": "classificacao",
            "modelo": "svc",
            "test_size": "25",
            "encodings": json.dumps({"0": "numerico", "1": "ordinal"}),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    body = response.get_json()
    assert body["metodo"] == "classificacao"
    assert "svc" in body["modelos"]
    assert body["encodings_aplicados"] == {"area": "numerico", "cor": "ordinal"}
    assert body["avisos"] == []


@pytest.mark.parametrize(
    "encodings_invalido",
    [
        "{json-quebrado",
        json.dumps(["onehot"]),
        json.dumps({"abc": "onehot"}),
        json.dumps({"0": "estrategia_invalida"}),
    ],
)
def teste_api_analisar_rejeita_encodings_invalidos(encodings_invalido):
    response = client().post(
        "/api/analisar",
        data={
            "arquivo": (io.BytesIO(b"1,2,A\n3,4,A\n5,6,B\n7,8,B\n"), "dados.csv"),
            "metodo": "classificacao",
            "modelo": "svc",
            "test_size": "25",
            "encodings": encodings_invalido,
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert "erro" in response.get_json()


def teste_api_analisar_rejeita_todas_colunas_ignoradas():
    response = client().post(
        "/api/analisar",
        data={
            "arquivo": (io.BytesIO(b"1,2,A\n3,4,A\n5,6,B\n7,8,B\n"), "dados.csv"),
            "metodo": "classificacao",
            "modelo": "svc",
            "test_size": "25",
            "encodings": json.dumps({"0": "ignorar", "1": "ignorar"}),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert "pelo menos uma coluna" in response.get_json()["erro"]


def teste_api_inspecionar_valida_arquivo_e_target():
    sem_arquivo = client().post("/api/inspecionar", data={})
    assert sem_arquivo.status_code == 400

    extensao_invalida = client().post(
        "/api/inspecionar",
        data={"arquivo": (io.BytesIO(b"abc"), "dados.txt")},
        content_type="multipart/form-data",
    )
    assert extensao_invalida.status_code == 400

    target_fora = client().post(
        "/api/inspecionar",
        data={
            "arquivo": (io.BytesIO(b"a,b\n1,2\n3,4\n"), "dados.csv"),
            "target_column": "99",
        },
        content_type="multipart/form-data",
    )
    assert target_fora.status_code == 400
    assert "Target" in target_fora.get_json()["erro"]


def teste_frontend_inclui_painel_de_encoding_e_avisos():
    response = client().get("/")
    assert response.status_code == 200
    assert b"encoding-panel" in response.data
    assert b"analysis-warnings" in response.data
