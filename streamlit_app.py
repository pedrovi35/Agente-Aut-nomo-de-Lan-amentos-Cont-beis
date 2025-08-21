import os
import io
import re
import json
import time
import base64
from typing import List, Tuple, Optional, Dict

import streamlit as st
import pandas as pd
import numpy as np
from dateutil import parser as date_parser
from unidecode import unidecode
from rapidfuzz import fuzz
import pdfplumber
import pypdfium2 as pdfium
from PIL import Image
import pytesseract
import requests
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.base import BaseEstimator, TransformerMixin
import joblib

# ============================
# Tesseract OCR - detecção automática
# ============================
def ensure_tesseract(configured_path: Optional[str] = None) -> bool:
	try:
		import shutil
	except Exception:
		return False
	# prioridade: caminho informado -> env -> caminhos comuns -> PATH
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

# ============================
# Configurações gerais
# ============================
st.set_page_config(page_title="Agente de Lançamentos Contábeis", layout="wide")
MODELS_DIR = "models"
DATA_DIR = "data"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# ============================
# Plano de Categorias (resumo)
# ============================
CATEGORY_PLAN = [
	"Despesas com Diretoria / Antecipação de Lucros",
	"Despesas com Diretoria / Pró-Labore",
	"Despesas com Diretoria / INSS/IRRF sobre Pró-Labore",
	"Despesas com Diretoria / Plano de Saúde e Odontológico dos Sócios",
	"Despesas Administrativas / Copa e Cozinha",
	"Despesas Administrativas / Salários",
	"Despesas Administrativas / FGTS",
	"Despesas Administrativas / Honorários Contábeis",
	"Despesas Administrativas / Materiais de Escritório",
	"Despesas Financeiras / Tarifas Bancárias",
	"Receitas Operacionais",
	"Receitas Particulares (Clínica)",
	"Impostos",
	"Comerciais",
	"Outras"
]

FIXED_RULE_KEYWORDS = {
	# Diretoria pessoal/lazer
	"Diretoria_Pessoal": [
		"academia", "hotel", "viagem", "resort", "loja de roupas", "presente",
		"cafeteria", "starbucks", "restaurante", "bar", "lazer", "cinema",
		"uber", "99pop", "ifood", "rappi"
	],
	# Escritório contábil
	"Honorarios_Contabeis": ["escritorio contabil", "contabil", "contabilidade", "contador", "honorarios"] ,
	# Tarifas bancárias
	"Tarifas_Bancarias": ["tarifa", "cesta", "manutencao conta", "taxa", "anuidade", "iof"],
	# Entradas de clientes (receitas)
	"Receitas": ["cliente", "transferencia recebida", "pagamento recebido", "boleto recebido", "pix recebido", "deposito"]
}

STOPWORDS_FINANCEIRAS = set([
	"pagto", "pagamento", "pix", "pix recebido", "pix enviado", "ted", "tarifa", "compra", "cartao",
	"compra cartao", "debito", "credito", "doc", "cobranca", "boleto", "transf", "transferencia",
	"op", "operação", "operacao", "ref", "ref.", "id", "nfe", "nf", "ec", "estab.", "estab", "loja",
	"comp", "pag", "pgto", "cart", "visa", "master", "nubank", "itau", "bradesco", "santander"
])

SUPERMERCADO_PAT = re.compile(r"supermerc|carrefour|extra|dia |pao de acucar|assai|atacarejo|galeazzi|zafari|zaf\xE9|zafe", re.I)
COPA_COZINHA_HINTS = re.compile(r"\b(agua|mineral|cafe|filtro|descartavel|copos?|a\xE7ucar|açucar|c\xE1psula|capsula|c\xE1psulas|capsulas)\b", re.I)

# ============================
# Utilitários de texto e valores
# ============================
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


# Extração de contra-parte (quem paga / para quem vai)
COUNTERPARTY_STOPWORDS = STOPWORDS_FINANCEIRAS.union({
	"recebido", "enviado", "de", "do", "da", "dos", "das",
	"para", "p", "p/", "pro", "pra", "por", "favorecido", "beneficiario", "beneficiário",
	"pagador", "transferencia", "transferência", "doc", "ted", "pix", "credito", "crédito", "debito", "débito",
	"valor", "cpf", "cnpj", "banco", "agencia", "conta", "estabelecimento", "loja"
})


def extract_counterparty(description: str, amount: Optional[float]) -> Tuple[Optional[str], Optional[str]]:
	"""Retorna (direcao, nome): direcao em {"Recebido de", "Enviado para"} e nome da contra-parte."""
	if pd.isna(description):
		return None, None
	src = str(description).strip()
	direction = None
	if amount is not None:
		if amount > 0:
			direction = "Recebido de"
		else:
			direction = "Enviado para"
	# padrões direcionais
	patterns = []
	if direction == "Recebido de":
		patterns = [
			r"(?:pix|transfer(?:encia|ência)|doc|ted|credito|crédito|dep(?:osito|ósito)|recebido)\s*(?:via)?\s*(?:de|do|da|dos|das)\s+(.+)",
			r"(?:de|do|da|dos|das)\s+(.+)"
		]
	elif direction == "Enviado para":
		patterns = [
			r"(?:pix|transfer(?:encia|ência)|doc|ted|pagamento|envio|enviado)\s*(?:para|p/|pra|pro)\s+(.+)",
			r"(?:para|p/|pra|pro)\s+(.+)"
		]
	# padrões genéricos de campos
	patterns_fields = [
		r"(?:favorecido|beneficiario|beneficiário|pagador)\s*[:\-]\s*(.+)"
	]

	candidate = None
	for rgx in patterns + patterns_fields:
		m = re.search(rgx, src, flags=re.IGNORECASE)
		if m:
			candidate = m.group(1)
			break
	if not candidate:
		return direction, None
	# corta por delimitadores comuns
	candidate = re.split(r"\s+-\s+|\s+\|\s+|\s{2,}|\s+valor\b|\s+r\$|\s+cpf\b|\s+cnpj\b", candidate, maxsplit=1)[0]
	# remove lixo e tokens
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
	# limita tamanho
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
	# Trata formatos brasileiros e internacionais
	s = s.replace("R$", "").replace(" ", "")
	# se tiver mais vírgulas que pontos, assume br
	if s.count(",") > s.count("."):
		s = s.replace(".", "").replace(",", ".")
	else:
		s = s.replace(",", "")
	try:
		return float(s)
	except ValueError:
		# tenta capturar sinais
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

# ============================
# Ingestão de Arquivos
# ============================
def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
	cols = {c: normalize_text(c) for c in df.columns}
	df = df.rename(columns=cols)
	# Mapear possíveis nomes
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
	# Se banco separa débito e crédito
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


def read_csv_xlsx(file: io.BytesIO, name: str) -> pd.DataFrame:
	try:
		if name.lower().endswith(".csv"):
			df = pd.read_csv(file, sep=None, engine="python", encoding="utf-8")
		else:
			df = pd.read_excel(file)
		return _standardize_columns(df)
	except UnicodeDecodeError:
		file.seek(0)
		df = pd.read_csv(file, sep=None, engine="python", encoding="latin-1")
		return _standardize_columns(df)


def read_pdf(file: io.BytesIO) -> pd.DataFrame:
	file.seek(0)
	dfs: List[pd.DataFrame] = []
	# Primeiro tenta extrair tabelas
	file.seek(0)
	with pdfplumber.open(file) as pdf:
		for page in pdf.pages:
			tables = page.extract_tables()
			for tbl in tables or []:
				df = pd.DataFrame(tbl)
				if df.shape[1] >= 3:
					try:
						df = _standardize_columns(df)
						dfs.append(df)
					except Exception:
						pass
	if dfs:
		merged = pd.concat(dfs, ignore_index=True)
		return merged
	# Segunda tentativa: extrair texto nativo (sem OCR)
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
	# Fallback: OCR linha a linha
	file.seek(0)
	if not ensure_tesseract(st.session_state.get("tesseract_path")):
		raise ValueError("Tesseract não encontrado. Instale e/ou informe o caminho nas configurações.")
	pdf_reader = pdfium.PdfDocument(file)
	rows = []
	date_re = re.compile(r"\b(\d{1,2}[\-/]\d{1,2}[\-/]\d{2,4})\b")
	money_re = re.compile(r"[-+]?\s?(?:R\$\s*)?[0-9\.\,]{1,}\d{2}")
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
				date_str = m_date.group(1)
				amount_str = m_money[-1].group(0)  # último número costuma ser o valor
				desc = line
				rows.append({"date": date_str, "description": desc, "amount": amount_str})
	if not rows:
		raise ValueError("OCR não encontrou linhas válidas no PDF. Tente PDF nativo ou melhore a qualidade.")
	return pd.DataFrame(rows)


# ============================
# Pré-processamento
# ============================
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
	out = df.copy()
	out["date"] = out["date"].apply(parse_date_any)
	out["amount"] = out["amount"].apply(parse_amount)
	out["description_clean"] = out["description"].apply(clean_description)
	out = out.dropna(subset=["date", "amount"]).reset_index(drop=True)
	return out


# ============================
# Regras Especiais
# ============================
def apply_special_rules(desc: str, amount: float) -> Tuple[Optional[str], float, Optional[str]]:
	nd = normalize_text(desc)
	# Tarifas bancárias
	for kw in FIXED_RULE_KEYWORDS["Tarifas_Bancarias"]:
		if kw in nd:
			return ("Despesas Financeiras / Tarifas Bancárias", 0.98, None)
	# Escritório contábil
	for kw in FIXED_RULE_KEYWORDS["Honorarios_Contabeis"]:
		if kw in nd:
			return ("Despesas Administrativas / Honorários Contábeis", 0.95, None)
	# Receitas
	if amount and amount > 0:
		for kw in FIXED_RULE_KEYWORDS["Receitas"]:
			if kw in nd:
				return ("Receitas Operacionais", 0.92, None)
	# Supermercados
	if SUPERMERCADO_PAT.search(nd):
		if COPA_COZINHA_HINTS.search(nd):
			return ("Despesas Administrativas / Copa e Cozinha", 0.9, None)
		else:
			return ("Despesas com Diretoria / Antecipação de Lucros", 0.8, "Possível despesa pessoal em supermercado")
	# Pessoais/lazer
	for kw in FIXED_RULE_KEYWORDS["Diretoria_Pessoal"]:
		if kw in nd:
			return ("Despesas com Diretoria / Antecipação de Lucros", 0.9, "Despesa pessoal encontrada na conta empresarial")
	return (None, 0.0, None)


# ============================
# Embeddings + Classificador (ML/DL)
# ============================
class EmbeddingTransformer(BaseEstimator, TransformerMixin):
	def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
		self.model_name = model_name
		self.model = None

	def fit(self, X, y=None):
		from sentence_transformers import SentenceTransformer
		self.model = SentenceTransformer(self.model_name)
		return self

	def transform(self, X):
		if self.model is None:
			from sentence_transformers import SentenceTransformer
			self.model = SentenceTransformer(self.model_name)
		return self.model.encode(list(X), show_progress_bar=False, normalize_embeddings=True)


class ClassifierManager:
	def __init__(self, model_path: str = os.path.join(MODELS_DIR, "classifier.joblib")):
		self.model_path = model_path
		self.pipeline: Optional[Pipeline] = None
		self.label_encoder: Optional[LabelEncoder] = None
		self._load()

	def _load(self):
		if os.path.exists(self.model_path):
			obj = joblib.load(self.model_path)
			self.pipeline = obj["pipeline"]
			self.label_encoder = obj["label_encoder"]

	def _save(self):
		if self.pipeline is None or self.label_encoder is None:
			return
		joblib.dump({"pipeline": self.pipeline, "label_encoder": self.label_encoder}, self.model_path)

	def is_ready(self) -> bool:
		return self.pipeline is not None and self.label_encoder is not None

	def fit(self, texts: List[str], labels: List[str]):
		self.label_encoder = LabelEncoder()
		Y = self.label_encoder.fit_transform(labels)
		self.pipeline = Pipeline([
			("emb", EmbeddingTransformer()),
			("clf", SGDClassifier(loss="log_loss", max_iter=2000, tol=1e-3, random_state=42))
		])
		self.pipeline.fit(texts, Y)
		self._save()

	def partial_update(self, texts: List[str], labels: List[str]):
		# Para simplicidade, refit completo (SGD permitiria partial_fit, mas exige classes no início)
		if not self.is_ready():
			return self.fit(texts, labels)
		le_classes = list(self.label_encoder.classes_) if self.label_encoder else []
		all_texts = texts
		all_labels = labels
		# Carrega dataset histórico se existir
		hist_path = os.path.join(DATA_DIR, "labeled_data.csv")
		if os.path.exists(hist_path):
			old = pd.read_csv(hist_path)
			all_texts = list(old["description_clean"]) + texts
			all_labels = list(old["label"]) + labels
		return self.fit(all_texts, all_labels)

	def predict_proba(self, texts: List[str]) -> Tuple[np.ndarray, List[str]]:
		if not self.is_ready():
			# Modelo ainda não treinado: retorna probas uniformes
			labels = CATEGORY_PLAN
			proba = np.full((len(texts), len(labels)), 1.0 / len(labels))
			return proba, labels
		proba = self.pipeline.predict_proba(texts)
		labels = list(self.label_encoder.classes_)
		return proba, labels


# ============================
# Ollama (LLM) Fallback
# ============================
def ollama_available() -> bool:
	try:
		r = requests.get("http://localhost:11434/api/tags", timeout=1.5)
		return r.status_code == 200
	except Exception:
		return False


def llm_classify(description: str, amount: float, date_str: str, model_name: str, candidate_labels: List[str]) -> Tuple[Optional[str], float]:
	prompt = (
		"Classifique a transação abaixo em UMA única categoria do plano fornecido.\n"
		"Retorne apenas JSON no formato {\"categoria\": str, \"confianca\": float}.\n"
		f"Data: {date_str}\n"
		f"Valor: {amount}\n"
		f"Descrição: {description}\n\n"
		"Plano de Categorias:" + "\n- " + "\n- ".join(candidate_labels) + "\n"
	)
	payload = {
		"model": model_name,
		"prompt": prompt,
		"stream": False,
	}
	try:
		r = requests.post("http://localhost:11434/api/generate", json=payload, timeout=30)
		r.raise_for_status()
		text = r.json().get("response", "{}")
		m = re.search(r"\{[\s\S]*\}", text)
		if m:
			obj = json.loads(m.group(0))
			cat = obj.get("categoria")
			conf = float(obj.get("confianca", 0.7))
			if cat in candidate_labels:
				return cat, conf
			# tenta fuzzy
			best = max(candidate_labels, key=lambda c: fuzz.ratio(normalize_text(c), normalize_text(cat or "")))
			return best, conf
	except Exception:
		pass
	return None, 0.0


# ============================
# Validação
# ============================
def choose_label_with_threshold(proba_row: np.ndarray, labels: List[str], threshold: float = 0.7) -> Tuple[str, float, List[str]]:
	idx_sorted = np.argsort(proba_row)[::-1]
	top1_idx = int(idx_sorted[0])
	top2_idx = int(idx_sorted[1]) if len(idx_sorted) > 1 else top1_idx
	top3_idx = int(idx_sorted[2]) if len(idx_sorted) > 2 else top2_idx
	top1_label = labels[top1_idx]
	top2_label = labels[top2_idx]
	top3_label = labels[top3_idx]
	top1_p = float(proba_row[top1_idx])
	alternatives = [top2_label, top3_label]
	return top1_label, top1_p, alternatives


# ============================
# Persistência de feedback
# ============================
def save_feedback(df_processed: pd.DataFrame):
	path = os.path.join(DATA_DIR, "labeled_data.csv")
	cols = ["date", "amount", "description", "description_clean", "label"]
	if os.path.exists(path):
		old = pd.read_csv(path)
		new = pd.concat([old, df_processed[cols]], ignore_index=True)
		new.drop_duplicates(subset=["description_clean", "amount"], inplace=True)
		new.to_csv(path, index=False)
	else:
		df_processed[cols].to_csv(path, index=False)


# ============================
# UI Streamlit
# ============================
st.title("Agente Autônomo de Lançamentos Contábeis")

with st.sidebar:
	st.header("Parâmetros")
	llm_model = st.selectbox("Modelo Ollama", options=["qwen3:0.5b", "gemma:1b"], index=0)
	thresh = st.slider("Limite de confiança para sinalização", min_value=0.5, max_value=0.95, value=0.7, step=0.01)
	use_llm = st.checkbox("Usar Ollama como fallback", value=True)
	st.caption("Certifique-se que o Ollama esteja rodando localmente.")
	st.divider()
	st.subheader("OCR (Tesseract)")
	st.caption("Para PDFs escaneados. Informe o caminho do executável se necessário.")
	tesseract_input = st.text_input("Caminho do tesseract.exe (opcional)", value=st.session_state.get("tesseract_path", ""))
	if tesserract_path := tesseract_input:
		st.session_state["tesseract_path"] = tesserract_path
	ok_tess = ensure_tesseract(st.session_state.get("tesseract_path"))
	if ok_tess:
		st.success("Tesseract detectado.")
	else:
		st.warning("Tesseract não detectado. PDFs escaneados requerem OCR.")

uploaded_files = st.file_uploader("Envie extratos (CSV, XLSX, PDF)", type=["csv", "xlsx", "pdf"], accept_multiple_files=True)

if "clf" not in st.session_state:
	st.session_state.clf = ClassifierManager()

if st.button("Processar"):
	if not uploaded_files:
		st.warning("Envie ao menos um arquivo.")
		st.stop()

	frames = []
	for uf in uploaded_files:
		name = uf.name
		b = io.BytesIO(uf.read())
		try:
			if name.lower().endswith((".csv", ".xlsx")):
				df_raw = read_csv_xlsx(b, name)
			elif name.lower().endswith(".pdf"):
				df_raw = read_pdf(b)
			else:
				raise ValueError("Formato não suportado")
			frames.append(df_raw)
		except Exception as e:
			st.error(f"Falha ao ler {name}: {e}")

	if not frames:
		st.stop()

	df_all = pd.concat(frames, ignore_index=True)
	df_prep = preprocess(df_all)

	# Regras
	cats_rule = []
	confs_rule = []
	alerts = []
	for i, row in df_prep.iterrows():
		cat, conf, alert = apply_special_rules(row["description"], row["amount"])
		cats_rule.append(cat)
		confs_rule.append(conf)
		alerts.append(alert)

	# ML/DL
	proba, labels = st.session_state.clf.predict_proba(df_prep["description_clean"].tolist())
	preds = []
	pred_confs = []
	alts = []
	# Contra-parte
	counter_dirs = []
	counter_names = []
	for i in range(len(df_prep)):
		if cats_rule[i] is not None and confs_rule[i] >= 0.9:
			preds.append(cats_rule[i])
			pred_confs.append(confs_rule[i])
			alts.append([])
			# contra-parte
			dir_i, name_i = extract_counterparty(df_prep.loc[i, "description"], float(df_prep.loc[i, "amount"]))
			counter_dirs.append(dir_i)
			counter_names.append(name_i)
			continue
		lab, p, alt = choose_label_with_threshold(proba[i], labels, thresh)
		preds.append(lab)
		pred_confs.append(p)
		alts.append(alt)
		# contra-parte
		dir_i, name_i = extract_counterparty(df_prep.loc[i, "description"], float(df_prep.loc[i, "amount"]))
		counter_dirs.append(dir_i)
		counter_names.append(name_i)

	# Fallback LLM para baixa confiança
	if use_llm and ollama_available():
		for i in range(len(df_prep)):
			if pred_confs[i] < thresh:
				llm_cat, llm_conf = llm_classify(df_prep.loc[i, "description"], float(df_prep.loc[i, "amount"]), df_prep.loc[i, "date"], llm_model, CATEGORY_PLAN)
				if llm_cat:
					preds[i] = llm_cat
					pred_confs[i] = max(pred_confs[i], llm_conf)

	# Consolida alertas
	final_alerts = []
	for i in range(len(df_prep)):
		alert = alerts[i]
		if preds[i].startswith("Despesas com Diretoria / Antecipação de Lucros") and alert is None and df_prep.loc[i, "amount"] < 0:
			alert = "Despesa pessoal encontrada na conta empresarial"
		final_alerts.append(alert)

	result = df_prep.copy()
	result["Categoria"] = preds
	result["Confiabilidade"] = [round(c * 100, 1) for c in pred_confs]
	result["Alerta"] = final_alerts
	# contra-parte em colunas separadas
	recebido_de = []
	enviado_para = []
	for i in range(len(df_prep)):
		if counter_dirs[i] == "Recebido de":
			recebido_de.append(counter_names[i])
			enviado_para.append(None)
		elif counter_dirs[i] == "Enviado para":
			recebido_de.append(None)
			enviado_para.append(counter_names[i])
		else:
			recebido_de.append(None)
			enviado_para.append(None)
	result["Recebido de"] = recebido_de
	result["Enviado para"] = enviado_para
	# alternativas (duas)
	alt_text = []
	for i in range(len(df_prep)):
		alts_i = alts[i] if i < len(alts) else []
		alt_text.append(" | ".join(alts_i[:2]))
	result["Alternativas"] = alt_text
	# descrição resumida
	result["Descrição resumida"] = result["description_clean"].apply(lambda s: " ".join(s.split()[:8]))

	# Sinalização < threshold
	result["Sinalizar"] = [c/100.0 < thresh for c in result["Confiabilidade"]]

	st.subheader("Resultados")
	st.dataframe(result[["date", "amount", "Categoria", "Recebido de", "Enviado para", "Descrição resumida", "Confiabilidade", "Alerta", "Alternativas", "Sinalizar"]], use_container_width=True)

	st.markdown("Edite categorias abaixo para feedback e aprendizado contínuo:")
	editable = result[["date", "amount", "description", "description_clean", "Categoria", "Recebido de", "Enviado para", "Confiabilidade", "Alerta", "Alternativas"]].copy()
	editable.rename(columns={"Categoria": "label"}, inplace=True)
	edited = st.data_editor(editable, num_rows="dynamic", use_container_width=True, key="editor")

	col1, col2, col3 = st.columns(3)
	with col1:
		if st.button("Exportar CSV"):
			export_df = pd.DataFrame({
				"Data": result["date"],
				"Valor": result["amount"],
				"Categoria (plano detalhado)": edited["label"],
				"Recebido de": result["Recebido de"],
				"Enviado para": result["Enviado para"],
				"Descrição resumida": result["Descrição resumida"],
				"Confiabilidade (%)": result["Confiabilidade"],
				"Alerta": result["Alerta"],
			})
			st.download_button("Baixar CSV", data=export_df.to_csv(index=False).encode("utf-8"), file_name="lancamentos_classificados.csv", mime="text/csv")
	with col2:
		if st.button("Exportar JSON"):
			export_df = pd.DataFrame({
				"Data": result["date"],
				"Valor": result["amount"],
				"Categoria (plano detalhado)": edited["label"],
				"Recebido de": result["Recebido de"],
				"Enviado para": result["Enviado para"],
				"Descrição resumida": result["Descrição resumida"],
				"Confiabilidade (%)": result["Confiabilidade"],
				"Alerta": result["Alerta"],
			})
			st.download_button("Baixar JSON", data=export_df.to_json(orient="records", force_ascii=False).encode("utf-8"), file_name="lancamentos_classificados.json", mime="application/json")
	with col3:
		if st.button("Aplicar Feedback e Treinar"):
			# Salva e treina
			save_feedback(edited)
			st.session_state.clf.partial_update(edited["description_clean"].tolist(), edited["label"].tolist())
			st.success("Feedback aplicado e modelo atualizado.")

	st.info("Dica: marque linhas com baixa confiança, corrija a categoria e clique em Aplicar Feedback para melhorar o modelo.")
