# Agente Autônomo de Lançamentos Contábeis (Streamlit)

## Requisitos
- Python 3.10+
- Windows: opcional para OCR instalar Tesseract (https://tesseract-ocr.github.io/tessdoc/Installation.html)
- Ollama (opcional para fallback LLM) com modelos `qwen3:0.5b` ou `gemma:1b`

## Instalação
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Para OCR em PDF, instale o Tesseract e garanta que `pytesseract` encontra o executável no PATH.

## Executar
```powershell
streamlit run streamlit_app.py
```

## Uso
- Faça upload de extratos (`.csv`, `.xlsx`, `.pdf`).
- Ajuste o threshold e selecione o modelo do Ollama (se habilitado).
- Revise as categorias e aplique feedback para aprendizado contínuo.
- Exporte em CSV ou JSON.

## Notas
- Modelos de ML: embeddings (Sentence-Transformers) + SGDClassifier (suporte a atualização incremental por refit completo).
- Regras especiais implementadas para despesas pessoais, supermercados, honorários contábeis e tarifas bancárias.
- Validação: linhas com confiança < 70% são sinalizadas e recebem alternativas no backend.
