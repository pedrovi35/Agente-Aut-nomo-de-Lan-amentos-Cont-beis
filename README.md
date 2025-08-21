
# Agente Autônomo de Lançamentos Contábeis (Streamlit)

Este projeto implementa um agente autônomo para classificar e processar lançamentos contábeis a partir de extratos bancários. A aplicação utiliza uma combinação de regras fixas, modelos de machine learning e, opcionalmente, um LLM local (Ollama) para categorizar transações de forma eficiente.

## Funcionalidades Principais

* **Ingestão de Dados:** Lê e processa extratos nos formatos CSV, XLSX e PDF. Para PDFs escaneados, utiliza OCR (Tesseract) para extrair texto.
* **Pré-processamento:** Limpa e normaliza as descrições das transações para prepará-las para a análise. Identifica e extrai a contraparte (quem paga ou recebe) de cada transação.
* **Classificação Híbrida:**
    * **Regras Fixas:** Categoriza transações de alta confiabilidade com base em palavras-chave predefinidas, como tarifas bancárias, honorários contábeis e despesas pessoais.
    * **Machine Learning:** Utiliza embeddings de sentenças (Sentence-Transformers) e um classificador SGD para categorizar transações. O modelo pode ser atualizado com feedback do usuário para aprendizado contínuo.
    * **Fallback com LLM:** Caso a confiança do modelo de ML seja baixa, a aplicação pode usar um modelo local do Ollama (`qwen3:0.5b` ou `gemma:1b`) para uma classificação mais robusta.
* **Interface Interativa:** A interface Streamlit permite fazer o upload dos arquivos, revisar os resultados, editar as categorias manualmente e exportar os dados em CSV, JSON ou Excel.
* **Feedback e Treinamento:** Permite que o usuário corrija a categoria de uma transação, salvando o feedback para retreinar e melhorar o modelo de ML.

## Requisitos

* Python 3.10+
* Windows: opcionalmente, instale o Tesseract para OCR em PDFs (disponível em https://tesseract-ocr.github.io/tessdoc/Installation.html).
* Ollama (opcional) com modelos `qwen3:0.5b` ou `gemma:1b` instalados localmente para a função de fallback com LLM.

As dependências Python podem ser instaladas com o comando:

```powershell
pip install -r requirements.txt
````

As dependências são: `streamlit`, `pandas`, `numpy`, `scikit-learn`, `sentence-transformers`, `requests`, `python-dateutil`, `pdfplumber`, `pypdfium2`, `Pillow`, `pytesseract`, `unidecode`, `joblib`, `openpyxl`, `rapidfuzz`.

## Instalação e Execução

1.  **Clone o repositório:**

    ```powershell
    git clone [https://github.com/pedrovi35/agente-aut-nomo-de-lan-amentos-cont-beis](https://github.com/pedrovi35/agente-aut-nomo-de-lan-amentos-cont-beis)
    cd agente-aut-nomo-de-lan-amentos-cont-beis
    ```

2.  **Crie e ative um ambiente virtual:**

    ```powershell
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    ```

3.  **Instale as dependências:**

    ```powershell
    pip install -r requirements.txt
    ```

4.  **Execute a aplicação Streamlit:**

    ```powershell
    streamlit run streamlit_app.py
    ```

## Uso

1.  Abra a aplicação no seu navegador (geralmente em `http://localhost:8501`).
2.  Faça o upload dos seus arquivos de extrato (`.csv`, `.xlsx`, `.pdf`).
3.  Ajuste o limite de confiança e escolha o modelo Ollama na barra lateral, se desejar usar o fallback.
4.  Clique no botão "Processar" para iniciar a classificação.
5.  Revise os resultados na tabela, corrija as categorias se necessário e use o botão "Aplicar Feedback e Treinar" para melhorar o modelo de ML.
6.  Exporte os dados processados nos formatos CSV, JSON ou Excel.

## Licença

Este projeto está sob a licença MIT. Para mais detalhes, consulte o arquivo `LICENSE` no repositório.

```
```
