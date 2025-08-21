import io
import os
import io
from typing import List, Tuple

import pandas as pd
import streamlit as st
import altair as alt

from agent import AccountingAgent


def render_app():
	st.set_page_config(page_title="Agente de Lançamentos Contábeis", layout="wide")
	st.title("Agente Autônomo de Lançamentos Contábeis")

	# Tema simples (pode ser expandido)
	st.markdown(
		"""
		<style>
			.reportview-container .main .block-container{max-width: 1400px;}
			.kpi-card{background:#0f172a10;padding:12px;border-radius:8px;border:1px solid #0f172a20}
		</style>
		""",
		unsafe_allow_html=True,
	)

	with st.sidebar:
		st.header("Parâmetros")
		llm_model = st.selectbox("Modelo Ollama", options=["qwen3:0.5b", "gemma:1b"], index=0)
		thresh = st.slider("Limite de confiança para sinalização", min_value=0.5, max_value=0.95, value=0.7, step=0.01)
		use_llm = st.checkbox("Usar Ollama como fallback", value=True)
		st.caption("Certifique-se que o Ollama esteja rodando localmente.")
		st.divider()
		st.subheader("OCR (Tesseract)")
		tesseract_path = st.text_input("Caminho do tesseract.exe (opcional)", value="")

	uploaded_files = st.file_uploader("Envie extratos (CSV, XLSX, PDF)", type=["csv", "xlsx", "pdf"], accept_multiple_files=True)

	# Filtros
	st.sidebar.header("Filtros")
	periodo = st.sidebar.date_input("Período (início, fim)", value=None)
	categorias_sel = st.sidebar.multiselect("Categorias", options=[], default=[])
	valor_min = st.sidebar.number_input("Valor mínimo", value=0.0, step=10.0)
	valor_max = st.sidebar.number_input("Valor máximo", value=0.0, step=10.0)
	remover_duplicatas = st.sidebar.checkbox("Remover duplicatas (data+valor+descrição)", value=True)

	if "agent" not in st.session_state:
		st.session_state.agent = AccountingAgent()

	if st.button("Processar"):
		if not uploaded_files:
			st.warning("Envie ao menos um arquivo.")
			st.stop()
		files: List[Tuple[bytes, str]] = [(f.read(), f.name) for f in uploaded_files]
		try:
			raw_df = st.session_state.agent.read_files(files, tesseract_path)
		except Exception as e:
			st.error(f"Falha na leitura: {e}")
			st.stop()
		result = st.session_state.agent.process(raw_df, thresh, use_llm, llm_model)

		# Deduplicação opcional
		dup_count = 0
		if remover_duplicatas:
			before = len(result)
			result = result.drop_duplicates(subset=["date", "amount", "description"]).reset_index(drop=True)
			dup_count = before - len(result)

		# Ajusta opções de categoria após processamento
		st.sidebar.multiselect
		categorias_unicas = sorted(list(result["Categoria"].dropna().unique()))
		if not categorias_sel:
			categorias_sel = categorias_unicas

		# Filtro por período e valores
		f = result.copy()
		if periodo and isinstance(periodo, tuple) and len(periodo) == 2 and all(periodo):
			ini, fim = periodo
			f = f[(f["date"] >= pd.to_datetime(ini).strftime("%Y-%m-%d")) & (f["date"] <= pd.to_datetime(fim).strftime("%Y-%m-%d"))]
		if valor_max and valor_max > 0:
			f = f[(f["amount"].abs() >= valor_min) & (f["amount"].abs() <= valor_max)]
		else:
			f = f[(f["amount"].abs() >= valor_min)]
		if categorias_sel:
			f = f[f["Categoria"].isin(categorias_sel)]

		# KPIs
		total_entradas = float(f.loc[f["amount"] > 0, "amount"].sum())
		total_saidas = float(f.loc[f["amount"] < 0, "amount"].sum())
		pct_alta = float((f["Confiabilidade"] >= (thresh * 100)).mean() * 100) if len(f) else 0.0
		pct_baixa = 100.0 - pct_alta
		k1, k2, k3, k4 = st.columns(4)
		with k1:
			st.markdown('<div class="kpi-card">', unsafe_allow_html=True)
			st.metric("Total Entradas", f"R$ {total_entradas:,.2f}")
			st.markdown('</div>', unsafe_allow_html=True)
		with k2:
			st.markdown('<div class="kpi-card">', unsafe_allow_html=True)
			st.metric("Total Saídas", f"R$ {total_saidas:,.2f}")
			st.markdown('</div>', unsafe_allow_html=True)
		with k3:
			st.markdown('<div class="kpi-card">', unsafe_allow_html=True)
			st.metric("% Alta Confiança", f"{pct_alta:.1f}%")
			st.markdown('</div>', unsafe_allow_html=True)
		with k4:
			st.markdown('<div class="kpi-card">', unsafe_allow_html=True)
			st.metric("Duplicatas removidas", f"{dup_count}")
			st.markdown('</div>', unsafe_allow_html=True)

		st.subheader("Resultados")
		st.dataframe(f[["date", "amount", "Categoria", "Recebido de", "Enviado para", "Descrição resumida", "Confiabilidade", "Alerta", "Alternativas", "Sinalizar"]], use_container_width=True)

		editable = f[["date", "amount", "description", "description_clean", "Categoria", "Recebido de", "Enviado para", "Confiabilidade", "Alerta", "Alternativas"]].copy()
		editable.rename(columns={"Categoria": "label"}, inplace=True)
		edited = st.data_editor(editable, num_rows="dynamic", use_container_width=True, key="editor")

		# Gráficos: distribuição por categoria e heatmap temporal
		st.subheader("Distribuição por categoria")
		cat_counts = f.groupby("Categoria")["amount"].sum().reset_index().rename(columns={"amount": "total"})
		cat_chart = alt.Chart(cat_counts).mark_bar().encode(x=alt.X("total:Q", title="Total (R$)"), y=alt.Y("Categoria:N", sort='-x'), tooltip=["Categoria", "total"])
		st.altair_chart(cat_chart, use_container_width=True)

		st.subheader("Mapa de calor (saídas por dia da semana vs mês)")
		g = f.copy()
		g["date_dt"] = pd.to_datetime(g["date"])
		g["weekday"] = g["date_dt"].dt.day_name(locale='pt_BR').fillna("")
		g["month"] = g["date_dt"].dt.month_name(locale='pt_BR').fillna("")
		g["saida_abs"] = g["amount"].apply(lambda x: abs(x) if x < 0 else 0.0)
		heat = g.pivot_table(index="weekday", columns="month", values="saida_abs", aggfunc="sum", fill_value=0.0).reset_index().melt(id_vars=["weekday"], var_name="month", value_name="total")
		hm = alt.Chart(heat).mark_rect().encode(x=alt.X("month:N", sort=None), y=alt.Y("weekday:N", sort=None), color=alt.Color("total:Q", scale=alt.Scale(scheme='blues')), tooltip=["weekday", "month", alt.Tooltip("total:Q", format=",.2f")])
		st.altair_chart(hm, use_container_width=True)

		col1, col2, col3 = st.columns(3)
		with col1:
			if st.button("Exportar CSV"):
				export_df = pd.DataFrame({
					"Data": f["date"],
					"Valor": f["amount"],
					"Categoria (plano detalhado)": edited["label"],
					"Recebido de": f["Recebido de"],
					"Enviado para": f["Enviado para"],
					"Descrição resumida": f["Descrição resumida"],
					"Confiabilidade (%)": f["Confiabilidade"],
					"Alerta": f["Alerta"],
				})
				st.download_button("Baixar CSV", data=export_df.to_csv(index=False).encode("utf-8"), file_name="lancamentos_classificados.csv", mime="text/csv")
		with col2:
			if st.button("Exportar JSON"):
				export_df = pd.DataFrame({
					"Data": f["date"],
					"Valor": f["amount"],
					"Categoria (plano detalhado)": edited["label"],
					"Recebido de": f["Recebido de"],
					"Enviado para": f["Enviado para"],
					"Descrição resumida": f["Descrição resumida"],
					"Confiabilidade (%)": f["Confiabilidade"],
					"Alerta": f["Alerta"],
				})
				st.download_button("Baixar JSON", data=export_df.to_json(orient="records", force_ascii=False).encode("utf-8"), file_name="lancamentos_classificados.json", mime="application/json")
		with col3:
			if st.button("Aplicar Feedback e Treinar"):
				from preprocessing import preprocess
				from classification import ClassifierManager
				# Persistência simples em CSV (poderá migrar para SQLite em etapa posterior)
				path = "data/labeled_data.csv"
				cols = ["date", "amount", "description", "description_clean", "label"]
				if os.path.exists(path):
					old = pd.read_csv(path)
					new = pd.concat([old, edited[cols]], ignore_index=True)
					new.drop_duplicates(subset=["description_clean", "amount"], inplace=True)
					new.to_csv(path, index=False)
				else:
					edited[cols].to_csv(path, index=False)
				st.session_state.agent.clf.partial_update(edited["description_clean"].tolist(), edited["label"].tolist())
				st.success("Feedback aplicado e modelo atualizado.")

		# Exportar Excel com múltiplas abas
		st.subheader("Exportar Excel (múltiplas abas)")
		if st.button("Baixar Excel"):
			output = io.BytesIO()
			with pd.ExcelWriter(output, engine="openpyxl") as writer:
				f.to_excel(writer, sheet_name="Lancamentos", index=False)
				# Estatísticas
				stats = pd.DataFrame({
					"Métrica": ["Total Entradas", "Total Saídas", "% Alta Confiança", "% Baixa Confiança", "Duplicatas removidas"],
					"Valor": [total_entradas, total_saidas, pct_alta, pct_baixa, dup_count]
				})
				stats.to_excel(writer, sheet_name="Estatisticas", index=False)
				cat_counts.to_excel(writer, sheet_name="PorCategoria", index=False)
				heat.to_excel(writer, sheet_name="HeatmapDados", index=False)
			output.seek(0)
			st.download_button("Download Excel", data=output.getvalue(), file_name="relatorio_contabil.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


