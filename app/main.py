import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from app.vision import backbone, predict
from app.rag import corpus, retrieve, answer, openai_answer

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="ATLAS / AD 2 Research", page_icon="◈", layout="wide")
st.markdown("<style>" + (ROOT / "assets/style.css").read_text() + "</style>", unsafe_allow_html=True)
components.html((ROOT / "assets/hero.html").read_text(), height=215, scrolling=False)
with st.sidebar:
    st.markdown("<div class='brand'>◈ &nbsp; ATLAS <span>AD 2</span></div>", unsafe_allow_html=True)
    st.caption("VISION · NLP · GROUNDED RAG")
    st.divider()
    category = "sheet_metal"
    folder = ROOT / "artifacts" / category
    trained = (folder / "neighbors.joblib").exists()
    st.write("**Catégorie :** Sheet Metal")
    st.write("**Vision :** " + ("modèle disponible" if trained else "en attente d'entraînement"))
    st.caption("Projet indépendant ; aucune affiliation à MVTec ni à Safran.AI.")

st.markdown("<div class='eyebrow'>RESEARCH WORKSPACE / SHEET METAL</div>", unsafe_allow_html=True)
st.title("Voir les défauts. Interroger les résultats.")
st.write("Inspection visuelle sur une version redimensionnée de MVTec AD 2, recherche NLP et réponses RAG fondées sur les sources du projet.")
st.caption("Données dérivées 256 × 256 : résultats non comparables au benchmark officiel haute résolution.")

evaluation_file = folder / "evaluation.json"
evaluation = json.loads(evaluation_file.read_text()) if evaluation_file.exists() else None
metrics = evaluation["metrics"] if evaluation else {}
cols = st.columns(4)
for col, label, value in zip(cols, ["CATÉGORIE", "TRAIN", "AUROC IMAGE", "AUROC PIXEL"],
    ["SHEET METAL", "PRÊT" if trained else "À LANCER", f"{metrics['image_auroc']:.3f}" if metrics.get("image_auroc") is not None else "—", f"{metrics['pixel_auroc']:.3f}" if metrics.get("pixel_auroc") is not None else "—"]):
    col.markdown(f"<div class='metric'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div></div>", unsafe_allow_html=True)

vision_tab, evaluation_tab, rag_tab, protocol_tab = st.tabs(["◈ Inspection", "▤ Évaluation", "◇ Assistant NLP / RAG", "◉ Protocole"])

@st.cache_resource
def models(path):
    return backbone(), joblib.load(path)

with vision_tab:
    if not trained:
        st.info("Lancez l'entraînement avec les commandes du README. Les données seules ne constituent pas un modèle entraîné.")
    else:
        upload = st.file_uploader("Image PNG ou JPG", type=["png", "jpg", "jpeg"])
        if upload:
            img = Image.open(upload).convert("RGB")
            net, memory = models(str(folder / "neighbors.joblib"))
            with st.spinner("Analyse des patches…"):
                score, heat = predict(net, memory, img)
            left, right = st.columns(2)
            left.image(img, caption="Image analysée", use_container_width=True)
            norm = (heat - heat.min()) / (np.ptp(heat) + 1e-8)
            fig = px.imshow(norm, color_continuous_scale="Turbo", zmin=0, zmax=1)
            fig.update_layout(height=470, paper_bgcolor="#101b2a", font_color="#e9f2f4", margin=dict(l=0,r=0,t=0,b=0))
            fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
            right.plotly_chart(fig, use_container_width=True)
            st.metric("Score de distance (pas une probabilité)", f"{score:.3f}")
            if metrics.get("validation_good_p95_threshold") is not None:
                st.write("Seuil issu uniquement des images normales de validation :", round(metrics["validation_good_p95_threshold"], 3))
                st.warning("Signal d'anomalie à examiner") if score > metrics["validation_good_p95_threshold"] else st.success("Score sous le seuil de validation")
            st.caption("La carte est normalisée par image pour l'affichage ; elle ne permet pas de comparer les scores de deux images.")

with evaluation_tab:
    if evaluation:
        st.subheader("Test public uniquement")
        st.json(metrics)
        frame = pd.DataFrame(evaluation["records"])
        fig = px.histogram(frame, x="score", color="type", nbins=30, barmode="overlay", color_discrete_sequence=["#32d2c1", "#ff926b"])
        fig.update_layout(paper_bgcolor="#101b2a", plot_bgcolor="#101b2a", font_color="#e9f2f4")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(frame, hide_index=True)
        st.caption("Les résultats du test privé exigent le serveur officiel MVTec ; aucune étiquette privée n'est inférée localement.")
    else:
        st.info("Aucun score enregistré : lancer l'évaluation après l'entraînement.")

with rag_tab:
    st.subheader("Interroger la méthode et les résultats")
    st.caption("Recherche TF-IDF locale ; génération RAG facultative avec Ollama ou OpenAI, sources visibles.")
    question = st.text_input("Question", placeholder="Quel est le protocole d'évaluation et quelles sont ses limites ?")
    provider = st.selectbox("Mode de réponse", ["Recherche documentaire", "Ollama local", "OpenAI API"])
    provided_key = st.text_input("Clé OpenAI (uniquement pour cette session)", type="password") if provider == "OpenAI API" else ""
    if provider == "OpenAI API":
        st.caption("La question et les extraits retrouvés sont transmis à OpenAI. La clé n'est pas enregistrée dans le projet.")
    docs = corpus(ROOT, folder)
    if st.button("Rechercher", type="primary") and question:
        found = retrieve(question, docs)
        if provider == "OpenAI API":
            response, generated = openai_answer(question, found, provided_key or os.getenv("OPENAI_API_KEY"), os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
        else:
            response, generated = answer(question, found, os.getenv("OLLAMA_URL") if provider == "Ollama local" else None, os.getenv("OLLAMA_MODEL", "qwen2.5:3b"))
        st.markdown(response)
        if provider == "Ollama local" and not generated:
            st.caption("Ollama doit être lancé et le modèle chargé pour générer une réponse.")
        for i, passage in enumerate(found, 1):
            with st.expander(f"[{i}] {passage['source']} · section {passage['section']} · similarité {passage['similarity']:.2f}"):
                st.write(passage["text"])
        if not found: st.info("Aucune source pertinente : reformulez votre question.")

with protocol_tab:
    st.markdown("""**Vision** : backbone ResNet18 ImageNet gelé ; patches des couches intermédiaires ; mémoire de patches normaux et voisin le plus proche. Cette baseline ne constitue pas un nouveau modèle de recherche.

**Séparation** : `train/good` pour la mémoire ; `validation/good` pour un seuil exploratoire au 95e percentile ; `test_public/good` et `test_public/bad` avec masques pour les métriques. Les images `test_private*` ne sont pas utilisées. Un score privé officiel exige le serveur MVTec.

**NLP/RAG** : les documents de méthode et les métriques réelles sont indexés ; les passages retrouvés sont affichés. Ollama est facultatif pour la génération locale. Le RAG explique le protocole et les résultats, il ne diagnostique pas une pièce à partir d'une question textuelle.""")
