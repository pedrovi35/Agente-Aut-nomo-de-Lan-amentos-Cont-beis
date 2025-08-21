import os
import re
import json
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import requests
from rapidfuzz import fuzz
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
import joblib

from preprocessing import normalize_text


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
	"Diretoria_Pessoal": [
		"academia", "hotel", "viagem", "resort", "loja de roupas", "presente",
		"cafeteria", "starbucks", "restaurante", "bar", "lazer", "cinema",
		"uber", "99pop", "ifood", "rappi"
	],
	"Honorarios_Contabeis": ["escritorio contabil", "contabil", "contabilidade", "contador", "honorarios"],
	"Tarifas_Bancarias": ["tarifa", "cesta", "manutencao conta", "taxa", "anuidade", "iof"],
	"Receitas": ["cliente", "transferencia recebida", "pagamento recebido", "boleto recebido", "pix recebido", "deposito"]
}


def apply_special_rules(desc: str, amount: float) -> Tuple[Optional[str], float, Optional[str]]:
	nd = normalize_text(desc)
	for kw in FIXED_RULE_KEYWORDS["Tarifas_Bancarias"]:
		if kw in nd:
			return ("Despesas Financeiras / Tarifas Bancárias", 0.98, None)
	for kw in FIXED_RULE_KEYWORDS["Honorarios_Contabeis"]:
		if kw in nd:
			return ("Despesas Administrativas / Honorários Contábeis", 0.95, None)
	if amount and amount > 0:
		for kw in FIXED_RULE_KEYWORDS["Receitas"]:
			if kw in nd:
				return ("Receitas Operacionais", 0.92, None)
	if re.search(r"supermerc|carrefour|extra|dia |pao de acucar|assai|atacarejo", nd):
		if re.search(r"\b(agua|mineral|cafe|filtro|descartavel|copos?|a\xE7ucar|açucar|capsula|capsulas)\b", nd):
			return ("Despesas Administrativas / Copa e Cozinha", 0.9, None)
		else:
			return ("Despesas com Diretoria / Antecipação de Lucros", 0.8, "Possível despesa pessoal em supermercado")
	for kw in FIXED_RULE_KEYWORDS["Diretoria_Pessoal"]:
		if kw in nd:
			return ("Despesas com Diretoria / Antecipação de Lucros", 0.9, "Despesa pessoal encontrada na conta empresarial")
	return (None, 0.0, None)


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
	def __init__(self, model_path: str = os.path.join("models", "classifier.joblib")):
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
		if not self.is_ready():
			return self.fit(texts, labels)
		from pathlib import Path
		data_path = Path("data/labeled_data.csv")
		all_texts = texts
		all_labels = labels
		if data_path.exists():
			old = pd.read_csv(data_path)
			all_texts = list(old["description_clean"]) + texts
			all_labels = list(old["label"]) + labels
		return self.fit(all_texts, all_labels)

	def predict_proba(self, texts: List[str]) -> Tuple[np.ndarray, List[str]]:
		if not self.is_ready():
			labels = CATEGORY_PLAN
			proba = np.full((len(texts), len(labels)), 1.0 / len(labels))
			return proba, labels
		proba = self.pipeline.predict_proba(texts)
		labels = list(self.label_encoder.classes_)
		return proba, labels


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
	payload = {"model": model_name, "prompt": prompt, "stream": False}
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
			best = max(candidate_labels, key=lambda c: fuzz.ratio(normalize_text(c), normalize_text(cat or "")))
			return best, conf
	except Exception:
		pass
	return None, 0.0


