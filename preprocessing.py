import re
from typing import Optional

import numpy as np
import pandas as pd
from dateutil import parser as date_parser
from unidecode import unidecode


STOPWORDS_FINANCEIRAS = set([
	"pagto", "pagamento", "pix", "pix recebido", "pix enviado", "ted", "tarifa", "compra", "cartao",
	"compra cartao", "debito", "credito", "doc", "cobranca", "boleto", "transf", "transferencia",
	"op", "operação", "operacao", "ref", "ref.", "id", "nfe", "nf", "ec", "estab.", "estab", "loja",
	"comp", "pag", "pgto", "cart", "visa", "master", "nubank", "itau", "bradesco", "santander"
])

COUNTERPARTY_STOPWORDS = STOPWORDS_FINANCEIRAS.union({
	"recebido", "enviado", "de", "do", "da", "dos", "das",
	"para", "p", "p/", "pro", "pra", "por", "favorecido", "beneficiario", "beneficiário",
	"pagador", "transferencia", "transferência", "doc", "ted", "pix", "credito", "crédito", "debito", "débito",
	"valor", "cpf", "cnpj", "banco", "agencia", "conta", "estabelecimento", "loja"
})


def normalize_text(text: str) -> str:
	if pd.isna(text):
		return ""
	text = str(text)
	text = unidecode(text).lower()
	text = re.sub(r"\s+", " ", text).strip()
	return text


def clean_description(desc: str) -> str:
	norm = normalize_text(desc)
	parts = [w for w in re.split(r"[^a-z0-9]+", norm) if w and w not in STOPWORDS_FINANCEIRAS]
	return " ".join(parts)


def extract_counterparty(description: str, amount: Optional[float]):
	"""Retorna (direcao, nome): direcao em {"Recebido de", "Enviado para"} e nome."""
	if pd.isna(description):
		return None, None
	src = str(description).strip()
	direction = None
	if amount is not None:
		if amount > 0:
			direction = "Recebido de"
		else:
			direction = "Enviado para"
	patterns = []
	if direction == "Recebido de":
		patterns = [
			r"(?:pix|transfer(?:encia|ência)|doc|ted|credito|crédito|dep(?:osito|ósito)|recebido)\s*(?:via)?\s*(?:de|do|da|dos|das)\s+(.+)",
			r"(?:de|do|da|dos|das)\s+(.+)",
		]
	elif direction == "Enviado para":
		patterns = [
			r"(?:pix|transfer(?:encia|ência)|doc|ted|pagamento|envio|enviado)\s*(?:para|p/|pra|pro)\s+(.+)",
			r"(?:para|p/|pra|pro)\s+(.+)",
		]
	patterns_fields = [r"(?:favorecido|beneficiario|beneficiário|pagador)\s*[:\-]\s*(.+)"]
	candidate = None
	for rgx in patterns + patterns_fields:
		m = re.search(rgx, src, flags=re.IGNORECASE)
		if m:
			candidate = m.group(1)
			break
	if not candidate:
		return direction, None
	candidate = re.split(r"\s+-\s+|\s+\|\s+|\s{2,}|\s+valor\b|\s+r\$|\s+cpf\b|\s+cnpj\b", candidate, maxsplit=1)[0]
	words = [w for w in re.split(r"[^\w@\.-]+", candidate.strip()) if w]
	clean_words = []
	for w in words:
		wl = unidecode(w).lower()
		if wl.isdigit():
			continue
		if wl in COUNTERPARTY_STOPWORDS:
			continue
		clean_words.append(w)
	name = " ".join(clean_words).strip()
	parts = name.split()
	name = " ".join(parts[:6]) if parts else None
	if name and len(name) < 3:
		name = None
	return direction, name


def parse_amount(value) -> Optional[float]:
	if value is None or (isinstance(value, float) and np.isnan(value)):
		return None
	s = str(value).strip()
	if s == "":
		return None
	s = s.replace("R$", "").replace(" ", "")
	if s.count(",") > s.count("."):
		s = s.replace(".", "").replace(",", ".")
	else:
		s = s.replace(",", "")
	try:
		return float(s)
	except ValueError:
		try:
			return float(re.sub(r"[^0-9\.-]", "", s))
		except Exception:
			return None


def parse_date_any(s: str) -> Optional[str]:
	if pd.isna(s):
		return None
	try:
		d = date_parser.parse(str(s), dayfirst=True, fuzzy=True)
		return d.strftime("%Y-%m-%d")
	except Exception:
		return None


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
	cols = {c: normalize_text(c) for c in df.columns}
	df = df.rename(columns=cols)
	date_col = None
	desc_col = None
	val_col = None
	for c in df.columns:
		if re.search(r"\bdata\b|date|dt\b", c):
			date_col = c if date_col is None else date_col
		if re.search(r"descricao|descrição|historico|hist\b|desc\b|detalhe|lancamento|lançamento", c):
			desc_col = c if desc_col is None else desc_col
		if re.search(r"valor|vlr|amount|preco|price|debito|credito|lanc\.|\bdr\b|\bcr\b", c):
			val_col = c if val_col is None else val_col
	if val_col is None:
		debit = None
		credit = None
		for c in df.columns:
			if re.search(r"debito|debito\b|deb\b|saida|sa\xEDda|saída", c):
				debit = c
			if re.search(r"credito|cred\b|entrada|entr\b", c):
				credit = c
		if debit or credit:
			df["__amount__"] = df.get(credit, 0).fillna(0).astype(float) - df.get(debit, 0).fillna(0).astype(float)
			val_col = "__amount__"
	if date_col is None or desc_col is None or val_col is None:
		raise ValueError("Não foi possível identificar colunas de data, descrição e valor.")
	return df[[date_col, desc_col, val_col]].rename(columns={date_col: "date", desc_col: "description", val_col: "amount"})


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
	out = df.copy()
	out["date"] = out["date"].apply(parse_date_any)
	out["amount"] = out["amount"].apply(parse_amount)
	out["description_clean"] = out["description"].apply(clean_description)
	out = out.dropna(subset=["date", "amount"]).reset_index(drop=True)
	return out


