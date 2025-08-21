import io
import os
import re
from typing import List, Optional

import pandas as pd
import pdfplumber
import pypdfium2 as pdfium
import pytesseract


def ensure_tesseract(configured_path: Optional[str] = None) -> bool:
	try:
		import shutil
	except Exception:
		return False
	if configured_path and os.path.exists(configured_path):
		pytesseract.pytesseract.tesseract_cmd = configured_path
		return True
	env_cmd = os.getenv("TESSERACT_CMD")
	if env_cmd and os.path.exists(env_cmd):
		pytesseract.pytesseract.tesseract_cmd = env_cmd
		return True
	candidates = [
		r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe",
		r"C:\\Program Files (x86)\\Tesseract-OCR\\tesseract.exe",
		os.path.expandvars(r"%LOCALAPPDATA%\\Programs\\Tesseract-OCR\\tesseract.exe"),
	]
	for p in candidates:
		if p and os.path.exists(p):
			pytesseract.pytesseract.tesseract_cmd = p
			return True
	which = shutil.which("tesseract")
	if which:
		pytesseract.pytesseract.tesseract_cmd = which
		return True
	return False


def read_csv_xlsx(file: io.BytesIO, name: str) -> pd.DataFrame:
	try:
		if name.lower().endswith(".csv"):
			df = pd.read_csv(file, sep=None, engine="python", encoding="utf-8")
		else:
			df = pd.read_excel(file)
		return df
	except UnicodeDecodeError:
		file.seek(0)
		df = pd.read_csv(file, sep=None, engine="python", encoding="latin-1")
		return df


def read_pdf(file: io.BytesIO, tesseract_path: Optional[str] = None) -> pd.DataFrame:
	file.seek(0)
	dfs: List[pd.DataFrame] = []
	# 1) Tabelas nativas
	file.seek(0)
	with pdfplumber.open(file) as pdf:
		for page in pdf.pages:
			tables = page.extract_tables()
			for tbl in tables or []:
				df = pd.DataFrame(tbl)
				if df.shape[1] >= 3:
					dfs.append(df)
	if dfs:
		return pd.concat(dfs, ignore_index=True)
	# 2) Texto nativo
	file.seek(0)
	rows_text = []
	try:
		with pdfplumber.open(file) as pdf:
			for page in pdf.pages:
				text = page.extract_text() or ""
				for line in text.splitlines():
					line_norm = line.strip()
					if not line_norm:
						continue
					date_re = re.compile(r"\b(\d{1,2}[\-/]\d{1,2}[\-/]\d{2,4})\b")
					money_re = re.compile(r"[-+]?\s?(?:R\$\s*)?[0-9\.,]{1,}\d{2}")
					m_date = date_re.search(line_norm)
					m_money = list(money_re.finditer(line_norm))
					if m_date and m_money:
						rows_text.append({"date": m_date.group(1), "description": line_norm, "amount": m_money[-1].group(0)})
	except Exception:
		pass
	if rows_text:
		return pd.DataFrame(rows_text)
	# 3) OCR
	file.seek(0)
	if not ensure_tesseract(tesseract_path):
		raise ValueError("Tesseract não encontrado. Instale e/ou informe o caminho.")
	pdf_reader = pdfium.PdfDocument(file)
	rows = []
	date_re = re.compile(r"\b(\d{1,2}[\-/]\d{1,2}[\-/]\d{2,4})\b")
	money_re = re.compile(r"[-+]?\s?(?:R\$\s*)?[0-9\.,]{1,}\d{2}")
	for i in range(len(pdf_reader)):
		page = pdf_reader.get_page(i)
		bitmap = page.render(scale=2).to_pil()
		text = pytesseract.image_to_string(bitmap, lang="por")
		for line in text.splitlines():
			if not line.strip():
				continue
			m_date = date_re.search(line)
			m_money = list(money_re.finditer(line))
			if m_date and m_money:
				rows.append({"date": m_date.group(1), "description": line, "amount": m_money[-1].group(0)})
	if not rows:
		raise ValueError("OCR não encontrou linhas válidas no PDF.")
	return pd.DataFrame(rows)


