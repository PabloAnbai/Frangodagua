# Plano de Implementação: Diagnóstico de Colunas e Encoding no Frangodagua

Este documento organiza, em **ordem de implementação**, o passo a passo para adicionar ao projeto **Frangodagua** a detecção de valores não numéricos, a classificação automática de tipos de colunas e o suporte a *encoding* (inspirado no fluxo do Weka: tipagem de atributos → encoding automático → sobrescrita manual), usando `scikit-learn`.

---

## Visão Geral dos Arquivos Envolvidos

| Arquivo | Ação | Responsabilidade |
| :--- | :--- | :--- |
| `preprocessamento.py` | **Criar** | Leitura unificada de CSV/XLSX, detecção de cabeçalho, inspeção de colunas/sujeira e montagem do `ColumnTransformer`. |
| `ml_clas_sk.py` | **Alterar** | Substituir `ler_csv`/`ler_arquivo` pelo novo módulo e aplicar encoding + `StandardScaler` apenas no `x_treino` (sem *data leakage*). |
| `ml_reg_sk.py` | **Alterar** | Mesmo ajuste da classificação, garantindo validação numérica também na coluna `target`. |
| `app.py` | **Alterar** | Criar `POST /api/inspecionar` e estender `POST /api/analisar` para receber `encodings` e devolver avisos/resumo. |
| `index.html` | **Alterar** | Adicionar o painel compacto de **Tipos e Encoding** na aba **Dados**. |
| `script.js` | **Alterar** | Chamar `/api/inspecionar` no upload, renderizar badges/alertas/seletores de encoding e enviar `encodings` em `runAnalysis`. |
| `tests/test_ml.py` e `tests/test_app.py` | **Alterar** | Cobrir tipagem, valores sujos, encodings (`onehot`, `ordinal`, `ignorar`), categorias inéditas no teste e novos contratos da API. |

---

## Ordem de Implementação

### Etapa 1 — Criar o módulo central `preprocessamento.py`

> **Objetivo:** eliminar a duplicação entre `ml_clas_sk.py` e `ml_reg_sk.py` e construir a camada de diagnóstico das colunas (equivalente ao `Attribute` do Weka).

- [ ] **1.1. Leitura unificada de arquivos**
  - Mover `ler_csv(dados)` e a leitura de `.csv`/`.xlsx` para `preprocessamento.py` em uma função única, por exemplo `carregar_dataframe(arquivo)`.
  - Manter o suporte aos encodings `("utf-8-sig", "cp1252", "iso-8859-1", "latin1")` e ao separador automático (`sep=None, engine="python"`).

- [ ] **1.2. Detecção de linha de cabeçalho**
  - Como hoje o projeto lê com `header=None`, criar uma heurística `detectar_cabecalho(df)`:
    - Se a linha 0 tiver valores textuais na maioria das colunas enquanto as linhas seguintes forem numéricas (ou tiverem tipos diferentes), tratar a linha 0 como nomes de colunas e usar `df.iloc[1:]` como dados.
    - Caso contrário, manter todas as linhas como dados e nomear as colunas como `Coluna 1`, `Coluna 2`, etc.
  - Garantir que isso não gere falso positivo de "valor não numérico" na linha 0.

- [ ] **1.3. Diagnóstico de valores não numéricos e tipagem (`inspecionar_colunas`)**
  - Criar `inspecionar_colunas(df, max_exemplos=5)` retornando, para cada coluna:
    - `indice` (int) e `nome` (str)
    - `n_nulos` (int) e `n_unicos` (int)
    - `tipo`: classificado em uma das categorias abaixo:
      - `numerica`: todos os valores não nulos convertem com `pd.to_numeric(..., errors="coerce")`.
      - `numerica_com_sujeira`: maioria dos valores não nulos (ex.: ≥ 70%) é numérica, mas existem valores que falharam na conversão.
      - `binaria`: coluna não numérica com exatamente 2 valores distintos.
      - `nominal`: coluna não numérica com 3 até `N` valores distintos (ex.: `<= 30` ou razão `unicos / linhas <= 0.5`).
      - `texto`: alta cardinalidade ou texto livre (ex.: nomes, IDs, frases).
    - `nao_numericos`: `{ "quantidade": int, "exemplos": list[str] }` (preenchido sempre que houver valores que impediram a coluna de ser numérica).
    - `encoding_sugerido`:
      - `numerica` / `numerica_com_sujeira` → `"numerico"`
      - `binaria` → `"onehot"` (com `drop="if_binary"`, gerando 1 coluna `0`/`1`)
      - `nominal` → `"onehot"`
      - `texto` → `"ignorar"` (evita explosão de colunas por padrão)

---

### Etapa 2 — Motor de Encoding (`ColumnTransformer`) em `preprocessamento.py`

> **Objetivo:** transformar colunas categóricas em numéricas de forma segura (equivalente ao `NominalToBinary` + `OrdinalToNumeric` do Weka), sem vazar dados do conjunto de teste para o treino.

- [ ] **2.1. Definir opções de encoding aceitas**
  - Constante `ENCODINGS_PERMITIDOS = ("auto", "numerico", "onehot", "ordinal", "ignorar")`.
  - Função `resolver_encodings(colunas_info, atributo_indices, encodings_usuario=None)`:
    - Para cada coluna de atributo, se o usuário não informou ou escolheu `"auto"`, usa `encoding_sugerido`.
    - Valida se todas as opções recebidas estão em `ENCODINGS_PERMITIDOS`.
    - Garante que restou pelo menos 1 coluna de atributo (não ignorada).

- [ ] **2.2. Tratamento de colunas `numerica_com_sujeira`**
  - Converter com `pd.to_numeric(..., errors="coerce")`.
  - Registrar aviso informando quantas linhas tinham valores inválidos e quais colunas/exemplos causaram o descarte (em vez de descartar silenciosamente).
  - Se sobrarem 0 linhas válidas, levantar `ValueError` com mensagem clara listando a coluna e os valores de exemplo encontrados.

- [ ] **2.3. Montagem do `ColumnTransformer`**
  - Criar `montar_preprocessador(colunas_numericas, colunas_onehot, colunas_ordinal, escalar_numericas=True)`:
    - **Numéricas:** `StandardScaler()` (quando `escalar_numericas=True`) ou `"passthrough"` (para árvores/ensembles).
    - **One-Hot (`onehot`):** `OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)`.
    - **Ordinal (`ordinal`):** `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)`.
    - **Ignoradas (`ignorar`):** omitidas (`remainder="drop"`).
  - Usar `SimpleImputer` (opcional, ex.: mediana para numéricas e moda para categóricas) ou manter `dropna` explícito com aviso — escolher uma estratégia consistente e documentar.

---

### Etapa 3 — Integrar nos módulos de ML (`ml_clas_sk.py` e `ml_reg_sk.py`)

> **Objetivo:** aplicar o pré-processamento **depois** do `train_test_split`, evitando *data leakage*, e atualizar os retornos.

- [ ] **3.1. Atualizar `ml_clas_sk.py`**
  - Substituir `ler_csv` e `ler_arquivo` pelas funções de `preprocessamento.py`.
  - Atualizar a assinatura de `executar(arquivo, test_size=0.2, modelo=None, configuracoes=None, target_column=None, encodings=None)`.
  - Manter a regra de que a coluna `target` na classificação **pode** ser textual/categórica.
  - Fazer `train_test_split` no `DataFrame` de atributos `X` e no vetor `y`.
  - Para `SVC` (sensível à escala): usar `Pipeline([("prep", prep_escalado), ("modelo", SVC(...))])`.
  - Para `RandomForestClassifier` (não precisa escalar numéricas): usar `Pipeline([("prep", prep_sem_escala), ("modelo", RandomForestClassifier(...))])`.
  - Retornar também `encodings_aplicados` e `avisos` no dicionário de saída.

- [ ] **3.2. Atualizar `ml_reg_sk.py`**
  - Substituir `ler_csv` e `ler_arquivo` pelas funções de `preprocessamento.py`.
  - Atualizar a assinatura de `executar(..., encodings=None)`.
  - Validar especificamente a coluna `target`: se houver valores não numéricos na Target em regressão, retornar erro detalhado indicando os valores encontrados (ex.: `"A coluna Target precisa ser numérica para regressão. Valores inválidos encontrados: 'alto', 'baixo'."`).
  - Usar `Pipeline` com `prep_escalado` para `lasso`, `elastic_net`, `ridge`, `svr_linear`, `svr_rbf`, `mlp`.
  - Usar `Pipeline` com `prep_sem_escala` para `random_forest`, `gradient_boosting`, `extra_trees`.
  - Retornar também `encodings_aplicados` e `avisos`.

---

### Etapa 4 — Atualizar a API em `app.py`

> **Objetivo:** expor o diagnóstico no momento do upload e aceitar as escolhas de encoding na execução.

- [ ] **4.1. Criar rota `POST /api/inspecionar`**
  - Receber `arquivo` (obrigatório, `.csv` ou `.xlsx`) e `target_column` (opcional).
  - Chamar `carregar_dataframe` + `inspecionar_colunas`.
  - Retornar JSON com:
    - `tem_cabecalho` (bool)
    - `linhas` (int)
    - `colunas` (lista com `indice`, `nome`, `tipo`, `n_unicos`, `n_nulos`, `nao_numericos`, `encoding_sugerido`).

- [ ] **4.2. Atualizar rota `POST /api/analisar`**
  - Ler o campo opcional `encodings = request.form.get("encodings")`.
  - Se informado, fazer `json.loads(encodings)`, validar que é um objeto `{indice: estrategia}` e converter as chaves para `int` (retornando `BadRequest` em caso de JSON ou valor inválido).
  - Repassar `encodings` para `ml_clas_sk.executar(...)` e `ml_reg_sk.executar(...)`.
  - Garantir que o JSON de retorno inclua `encodings_aplicados` e `avisos` sem quebrar os campos já existentes (`metodo`, `test_size`, `modelos`).

- [ ] **4.3. Reaproveitar leitura no `/api/perguntar` (opcional, recomendado)**
  - Trocar a chamada direta a `ml_clas_sk.ler_csv` em `resumir_arquivo` pela função unificada de `preprocessamento.py`.

---

### Etapa 5 — Interface na aba Dados (`index.html` e `script.js`)

> **Objetivo:** dar feedback imediato ao usuário no upload e permitir ajustar o encoding antes de treinar.

- [ ] **5.1. Estrutura HTML em `index.html`**
  - Dentro de `#dados-panel` (acima de `.excel-wrapper`), adicionar um container oculto por padrão, por exemplo `#encoding-panel`:
    - Área de alertas gerais (ex.: colunas com valores sujos ou Target não numérica em modo Regressão).
    - Lista/tabela compacta de colunas com: nome da coluna, badge do tipo detectado, exemplos de valores não numéricos (se houver) e `<select>` de encoding.

- [ ] **5.2. Inspeção automática no upload (`script.js`)**
  - Manter um estado em memória, ex.: `let inspecaoAtual = null;` e `let encodingsSelecionados = {};`.
  - No `change` do `fileInput`, chamar `renderDataPreview(selectedFile)` e `inspecionarArquivo(selectedFile)` (`POST /api/inspecionar`).
  - Preencher `#encoding-panel` com o retorno do servidor:
    - Badges coloridas por tipo (`Numérica`, `Binária`, `Nominal`, `Texto`, `Com sujeira`).
    - Exibir os exemplos exatos quando `nao_numericos.quantidade > 0`.
    - Inicializar `encodingsSelecionados` com `"auto"` (ou o sugerido) e atualizar quando o usuário alterar qualquer `<select>`.

- [ ] **5.3. Sincronização com Target e Tipo de Tarefa (`script.js`)**
  - Ao alterar `#target-column` ou `#task-type`:
    - Marcar a coluna Target como `TARGET` no painel (sem `<select>` de encoding).
    - Se `task-type === 'regressao'` e a Target não for `numerica`, exibir alerta claro no painel avisando que regressão exige Target numérica (mostrando exemplos dos valores inválidos).

- [ ] **5.4. Envio na análise e exibição de avisos (`script.js`)**
  - Em `runAnalysis(method, model)`, enviar `formData.append('encodings', JSON.stringify(encodingsSelecionados))` quando houver opções selecionadas.
  - Se a resposta de `/api/analisar` trouxer `avisos` não vazio, exibir os avisos de forma visível em `#analysis-status` (ou em um bloco de avisos na aba Resultados).

---

### Etapa 6 — Testes Automatizados (`tests/test_ml.py` e `tests/test_app.py`)

> **Objetivo:** garantir que nada quebre nos fluxos antigos e que todos os novos casos funcionem de forma confiável.

- [ ] **6.1. Testes unitários de pré-processamento (`tests/test_ml.py`)**
  - Detecção de cabeçalho (com cabeçalho textual vs. sem cabeçalho).
  - Classificação correta de colunas: `numerica`, `numerica_com_sujeira`, `binaria`, `nominal` e `texto`.
  - Retorno correto da quantidade e dos exemplos de valores não numéricos.
  - Classificação (`svc` e `random_forest`) com dataset misto (colunas numéricas + categóricas) usando `auto`, `onehot`, `ordinal` e `ignorar`.
  - Regressão (`ridge`, `random_forest`, etc.) com dataset misto e erro detalhado quando a Target contém texto.
  - Teste com categoria presente apenas no conjunto de teste (garantir que `handle_unknown="ignore"` não levante exceção).
  - Garantir que datasets 100% numéricos continuam funcionando exatamente como antes.

- [ ] **6.2. Testes de API (`tests/test_app.py`)**
  - `POST /api/inspecionar` com CSV e XLSX (retorna 200 e lista de colunas com tipos/exemplos).
  - `POST /api/analisar` com `encodings` válidos (retorna 200 + `encodings_aplicados`).
  - `POST /api/analisar` com `encodings` malformado ou estratégia inválida (retorna 400 com mensagem amigável).
  - `POST /api/analisar` com todas as colunas marcadas como `ignorar` (retorna 400).

---

## Checklist Final de Verificação (Critérios de Conclusão)

- [ ] Nenhum `fit` de encoder ou scaler acontece antes do `train_test_split`.
- [ ] Arquivos antigos (100% numéricos, com ou sem cabeçalho) continuam rodando sem regressão.
- [ ] Valores que impediram uma coluna de ser numérica aparecem claramente tanto no upload (aba Dados) quanto em mensagens de erro/aviso da análise.
- [ ] Trocar a coluna Target ou o Tipo de Tarefa atualiza corretamente os alertas na interface.
- [ ] Toda a suíte de testes (`pytest`) passa sem falhas.
