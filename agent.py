from typing import List, Tuple

import numpy as np
import pandas as pd

import io
from ingestion import read_csv_xlsx, read_pdf
from preprocessing import preprocess, standardize_columns, extract_counterparty
from classification import (
	apply_special_rules,
	ClassifierManager,
	ollama_available,
	llm_classify,
	CATEGORY_PLAN,
)


class AccountingAgent:
	def __init__(self):
		self.clf = ClassifierManager()

	def read_files(self, files: List[Tuple[bytes, str]], tesseract_path: str | None) -> pd.DataFrame:
		frames = []
		for content, name in files:
			b = io.BytesIO(content)
			if name.lower().endswith((".csv", ".xlsx")):
				df = read_csv_xlsx(b, name)
			elif name.lower().endswith(".pdf"):
				df = read_pdf(b, tesseract_path)
			else:
				continue
			frames.append(df)
		if not frames:
			raise ValueError("Nenhum arquivo válido processado.")
		return standardize_columns(pd.concat(frames, ignore_index=True))

	def process(self, df_raw: pd.DataFrame, threshold: float, use_llm: bool, llm_model: str) -> pd.DataFrame:
		df_prep = preprocess(df_raw)
		cats_rule, confs_rule, alerts = [], [], []
		for _, row in df_prep.iterrows():
			cat, conf, alert = apply_special_rules(row["description"], row["amount"])
			cats_rule.append(cat); confs_rule.append(conf); alerts.append(alert)
		proba, labels = self.clf.predict_proba(df_prep["description_clean"].tolist())
		preds, pred_confs, alts = [], [], []
		counter_dirs, counter_names = [], []
		for i in range(len(df_prep)):
			if cats_rule[i] is not None and confs_rule[i] >= 0.9:
				preds.append(cats_rule[i]); pred_confs.append(confs_rule[i]); alts.append([])
			else:
				idx = int(np.argsort(proba[i])[::-1][0])
				preds.append(labels[idx]); pred_confs.append(float(proba[i][idx]))
				alt_sorted = list(np.argsort(proba[i])[::-1][1:3])
				alts.append([labels[j] for j in alt_sorted])
			dir_i, name_i = extract_counterparty(df_prep.loc[i, "description"], float(df_prep.loc[i, "amount"]))
			counter_dirs.append(dir_i); counter_names.append(name_i)
		if use_llm and ollama_available():
			for i in range(len(df_prep)):
				if pred_confs[i] < threshold:
					llm_cat, llm_conf = llm_classify(df_prep.loc[i, "description"], float(df_prep.loc[i, "amount"]), df_prep.loc[i, "date"], llm_model, CATEGORY_PLAN)
					if llm_cat:
						preds[i] = llm_cat
						pred_confs[i] = max(pred_confs[i], llm_conf)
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
		recebido_de, enviado_para = [], []
		for i in range(len(df_prep)):
			if counter_dirs[i] == "Recebido de":
				recebido_de.append(counter_names[i]); enviado_para.append(None)
			elif counter_dirs[i] == "Enviado para":
				recebido_de.append(None); enviado_para.append(counter_names[i])
			else:
				recebido_de.append(None); enviado_para.append(None)
		result["Recebido de"] = recebido_de
		result["Enviado para"] = enviado_para
		result["Descrição resumida"] = result["description_clean"].apply(lambda s: " ".join(s.split()[:8]))
		result["Sinalizar"] = [c/100.0 < threshold for c in result["Confiabilidade"]]
		alt_text = []
		for i in range(len(df_prep)):
			alt_text.append(" | ".join(alts[i][:2] if i < len(alts) else []))
		result["Alternativas"] = alt_text
		return result


