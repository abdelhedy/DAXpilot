"""DAXpilot web interface: ask a business question by text or by voice, get the answer from Power BI.

Run:  streamlit run app.py      then open http://localhost:8501

The page works like a conversation:
- type a question in the bar at the bottom, or click the microphone in that bar and speak
  (speech recognition with Whisper, a Seq2Seq Transformer, on Groq);
- the question goes through the DAXpilot pipeline (NLP layer -> LLM -> DAX -> Power BI -> self-correction);
- the answer is written as a sentence, with the table or chart, and the DAX query and the reasoning
  can be opened underneath.
Without Power BI Desktop open, the page still writes the DAX query.
"""
import hashlib
import math
import re
import time

import pandas as pd
import streamlit as st

from src.assistant import ask, example_questions, nlp_available, to_english
from src.config import load_settings

st.set_page_config(page_title="DAXpilot", page_icon=":material/query_stats:", layout="centered",
                   initial_sidebar_state="expanded")

SETTINGS = load_settings()
MODES = {
    "nlp_retry": ("Complet", "Analyse NLP, bibliothèque de mesures et auto-correction"),
    "nlp": ("Analyse NLP", "Analyse NLP et bibliothèque de mesures, sans auto-correction"),
    "library": ("Bibliothèque", "Bibliothèque de mesures validées, sans analyse NLP"),
    "baseline": ("LLM seul", "Le modèle de langage seul, pour comparer"),
}
SUGGESTIONS = [
    "What was the total revenue in 2012?",
    "How many units were sold in each product category?",
    "What is the number of orders per sales territory country?",
    "Quel est le chiffre d'affaires par année ?",
]
USER_AVATAR = ":material/person:"
BOT_AVATAR = ":material/query_stats:"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stChatMessage, button, input, textarea {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif !important;
}
footer, [data-testid="stDecoration"] {visibility: hidden; height: 0;}
.block-container {padding-top: 3.8rem; padding-bottom: 7rem; max-width: 820px;}

.dp-header {display: flex; align-items: center; gap: .8rem; margin-bottom: .3rem;}
.dp-logo {width: 40px; height: 40px; border-radius: 12px;
  background: linear-gradient(135deg, #4f46e5 0%, #0ea5e9 100%);
  display: flex; align-items: center; justify-content: center; color: white; font-weight: 700; font-size: 1.05rem;}
.dp-title {font-size: 1.55rem; font-weight: 700; letter-spacing: -.02em; color: #0f172a; line-height: 1.1;}
.dp-sub {color: #64748b; font-size: .95rem; margin-top: .15rem;}

.dp-hello {margin: 3.5rem 0 1.2rem 0;}
.dp-hello h2 {font-size: 1.9rem; font-weight: 600; letter-spacing: -.02em; color: #0f172a; margin: 0;}
.dp-hello p {color: #64748b; font-size: 1.02rem; margin-top: .4rem;}

.dp-big {font-size: 2.1rem; font-weight: 700; letter-spacing: -.02em; color: #0f172a; margin: .2rem 0 .1rem 0;}
.dp-label {color: #64748b; font-size: .8rem; text-transform: uppercase; letter-spacing: .06em;}
.dp-note {color: #94a3b8; font-size: .82rem; margin-top: .2rem;}

.dp-status {display: inline-flex; align-items: center; gap: .45rem; font-size: .88rem; color: #334155;
  background: #eef2f7; border-radius: 999px; padding: .3rem .75rem;}
.dp-dot {width: 8px; height: 8px; border-radius: 50%;}
.dp-on {background: #22c55e; box-shadow: 0 0 0 3px rgba(34,197,94,.18);}
.dp-off {background: #f59e0b; box-shadow: 0 0 0 3px rgba(245,158,11,.18);}

[data-testid="stChatMessage"] {background: transparent; padding: .6rem 0;}
[data-testid="stExpander"] details {border-radius: 12px; border-color: #e2e8f0;}
[data-testid="stSidebar"] {background: #f8fafc;}
.dp-side-title {font-weight: 600; color: #0f172a; font-size: 1rem; margin-bottom: .2rem;}
.stButton button, .stDownloadButton button {border-radius: 10px;}
</style>
"""
st.html(CSS)

state = st.session_state
state.setdefault("messages", [])
state.setdefault("pending", None)
state.setdefault("last_audio", None)


# ---------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Je me prépare (chargement des modèles de langage, environ 30 secondes au premier lancement)...")
def check_nlp() -> str | None:
    """Load spaCy and the embedding index once, at start-up, so the first question is fast."""
    error = nlp_available()
    if error is None:
        try:
            from src.nlp.schema_linking import default_index
            default_index()
        except BaseException as e:
            error = f"{type(e).__name__}: {e}"
    return error


@st.cache_resource(show_spinner="Connexion à Power BI Desktop...")
def power_bi_connection():
    from src.pbi import connect

    return connect()


def get_connection():
    """(connection, None) or (None, reason). Power BI is optional."""
    try:
        return power_bi_connection(), None
    except BaseException as e:  # SystemExit when no .pbix is open, ImportError without pythonnet...
        return None, str(e) or type(e).__name__


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="dp-side-title">Réglages</div>', unsafe_allow_html=True)

    language = st.segmented_control("Je pose mes questions en", ["Français", "Anglais"], default="Français",
                                    help="L'analyse du langage travaille en anglais : une question en français "
                                         "est traduite automatiquement (par Whisper pour la voix).")
    french = language != "Anglais"

    nlp_error = check_nlp()
    modes = [m for m in MODES if m in SETTINGS["experiments"]]
    if nlp_error:
        modes = [m for m in modes if SETTINGS["experiments"][m]["schema"] == "full"
                 and not SETTINGS["experiments"][m]["entities"]]
    experiment = st.selectbox("Mode", modes, format_func=lambda m: MODES[m][0],
                              help="Le mode Complet donne les meilleurs résultats. "
                                   "Les autres servent à comparer pendant une démonstration.")
    st.caption(MODES[experiment][1])
    if nlp_error:
        st.caption(f"L'analyse NLP n'est pas disponible sur ce poste ({nlp_error[:120]}).")

    st.divider()
    use_pbi = st.toggle("Exécuter dans Power BI", value=True)
    conn, pbi_error = (get_connection() if use_pbi else (None, "désactivé"))
    if conn is not None:
        st.markdown('<span class="dp-status"><span class="dp-dot dp-on"></span>Power BI connecté</span>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<span class="dp-status"><span class="dp-dot dp-off"></span>Power BI non connecté</span>',
                    unsafe_allow_html=True)
        if use_pbi:
            st.caption("Ouvrez votre fichier .pbix dans Power BI Desktop. En attendant, "
                       "je vous montre la requête DAX sans l'exécuter.")
    if use_pbi and st.button("Reconnecter", icon=":material/refresh:", width="stretch"):
        power_bi_connection.clear()
        st.rerun()

    st.divider()
    if st.button("Nouvelle conversation", icon=":material/add_comment:", width="stretch"):
        state.messages = []
        st.rerun()
    st.caption(f"Modèle : {SETTINGS['llm']['model']}  \nVoix : Whisper")


# ---------------------------------------------------------------- formatting helpers
def fmt_number(v) -> str:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and math.isnan(v)):
        return str(v)
    s = f"{v:,.0f}" if abs(v) >= 100 or float(v).is_integer() else f"{v:,.2f}"
    return s.replace(",", " ")  # narrow space as thousands separator, French style


def pretty(name) -> str:
    """'FactInternetSales[TotalRevenue]' / 'Revenue_2012' -> 'Total revenue' / 'Revenue 2012'."""
    words = re.sub(r"(?<=[a-z])(?=[A-Z])|_", " ", str(name).split("[")[-1].rstrip("]")).split()
    return " ".join(words).capitalize() if words else str(name)


# ---------------------------------------------------------------- rendering
def render_user(msg: dict):
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(msg["text"])
        notes = []
        if msg.get("voice"):
            notes.append("dicté au micro")
        if msg.get("english") and msg["english"] != msg["text"]:
            notes.append(f"compris comme : « {msg['english']} »")
        if notes:
            st.markdown(f'<div class="dp-note">{" · ".join(notes)}</div>', unsafe_allow_html=True)


def render_table(df: pd.DataFrame):
    if df.shape == (1, 1):
        st.markdown(f'<div class="dp-label">{pretty(df.columns[0])}</div>'
                    f'<div class="dp-big">{fmt_number(df.iloc[0, 0])}</div>', unsafe_allow_html=True)
        return
    if len(df) == 1:
        cols = st.columns(min(len(df.columns), 4))
        for i, c in enumerate(df.columns[:4]):
            cols[i].markdown(f'<div class="dp-label">{pretty(c)}</div>'
                             f'<div class="dp-big" style="font-size:1.5rem">{fmt_number(df.iloc[0][c])}</div>',
                             unsafe_allow_html=True)
        return
    show = df.copy()
    show.columns = [pretty(c) for c in df.columns]
    show = show.loc[:, ~show.columns.duplicated()]
    first = show.columns[0]
    if (len(show.columns) > 1 and pd.api.types.is_integer_dtype(show[first])
            and show[first].between(1900, 2100).all()):  # years: a label, not a quantity
        show[first] = show[first].astype(str)
    numeric = [c for c in show.columns if pd.api.types.is_numeric_dtype(show[c])]
    labels = [c for c in show.columns if c not in numeric]
    if numeric and labels and 1 < len(show) <= 30:
        tab_chart, tab_table = st.tabs(["Graphique", "Tableau"])
        with tab_chart:
            st.bar_chart(show.set_index(labels[0])[numeric[0]], color="#4f46e5", height=320)
        with tab_table:
            st.dataframe(show, hide_index=True)
    else:
        st.dataframe(show, hide_index=True)


def render_bot(msg: dict, idx: int):
    out = msg["out"]
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        if msg.get("failure"):
            st.markdown(msg["failure"])
            return
        kind = out["output_type"]
        actual = out.get("actual")
        if kind == "cannot_answer":
            st.markdown("Je préfère ne pas répondre à cette question : les données du modèle ne permettent "
                        "pas d'y répondre de façon fiable.")
            st.markdown(f'<div class="dp-note">{out["content"]}</div>', unsafe_allow_html=True)
        elif kind == "truncated":
            st.markdown("Ma réponse a été coupée avant la fin. Pouvez-vous reposer la question ?")
        elif out.get("error"):
            st.markdown("J'ai écrit une requête, mais Power BI l'a refusée"
                        + (f", même après {out['attempts']} essais." if out["attempts"] > 1 else ".")
                        + " Essayez de reformuler la question.")
            st.markdown(f'<div class="dp-note">{out["error"]}</div>', unsafe_allow_html=True)
        elif actual is not None:
            if actual.empty or actual.isna().all().all():
                st.markdown("La requête a fonctionné, mais elle ne renvoie aucun résultat. "
                            "Vérifiez la période ou les filtres de la question.")
            else:
                st.markdown("Voici le résultat." if len(actual) == 1
                            else f"Voici ce que j'ai trouvé : {len(actual)} lignes.")
                render_table(actual)
            if out["attempts"] > 1:
                st.markdown(f'<div class="dp-note">Ma première requête ne fonctionnait pas, je l\'ai corrigée '
                            f'({out["attempts"]} essais).</div>', unsafe_allow_html=True)
        else:
            st.markdown("Power BI n'est pas connecté, je ne peux donc pas calculer le résultat. "
                        "Voici la requête DAX que j'exécuterais :")
            st.code(out["content"], language="sql")

        if kind == "dax" and (actual is not None or out.get("error")):
            with st.expander("Voir la requête DAX", icon=":material/code:"):
                st.code(out["content"], language="sql")
                st.download_button("Télécharger", out["content"], file_name="requete.dax",
                                   icon=":material/download:", key=f"dl_{idx}")
        with st.expander("Comment j'ai trouvé la réponse", icon=":material/psychology:"):
            if out.get("plan"):
                st.markdown(f"**Mon raisonnement.** {out['plan']}")
            nlp = out.get("nlp") or {}
            if nlp.get("frame"):
                st.markdown("**Ce que j'ai repéré dans la question** (spaCy et règles)")
                st.code(nlp["frame"], language="text")
            if nlp.get("linked_columns"):
                st.markdown(f"**Colonnes retenues** ({len(nlp['linked_columns'])}, par BM25, embeddings et RRF) : "
                            + ", ".join(f"`{c}`" for c in nlp["linked_columns"]))
            if nlp.get("linked_measures"):
                st.markdown("**Mesures utilisées** : " + ", ".join(f"`{m}`" for m in nlp["linked_measures"]))
            if len(out.get("trace", [])) > 1:
                st.markdown("**Mes essais successifs**")
                for step in out["trace"]:
                    result = str(step.get("power_bi", "non exécuté")).replace("row(s)", "ligne(s)").replace("empty result", "résultat vide")
                    st.markdown(f"Essai {step['attempt']} : {result}")
                    st.code(step["content"], language="sql")
            st.caption(f"Mode {MODES.get(msg['experiment'], (msg['experiment'],))[0]} · "
                       f"{out['attempts']} essai(s) · {out['prompt_tokens']} tokens · "
                       f"{out['latency_s']:.1f} s de calcul")


# ---------------------------------------------------------------- header and welcome
st.markdown("""
<div class="dp-header">
  <div class="dp-logo">DP</div>
  <div>
    <div class="dp-title">DAXpilot</div>
    <div class="dp-sub">Vos questions sur les ventes, traduites en DAX et calculées dans Power BI.</div>
  </div>
</div>""", unsafe_allow_html=True)


def pick_suggestion():
    if state.get("suggestion"):
        state.pending = {"text": state.suggestion, "voice": False}
    state.suggestion = None


if not state.messages and state.pending is None:
    st.markdown("""
<div class="dp-hello">
  <h2>Bonjour, que voulez-vous savoir ?</h2>
  <p>Écrivez votre question en bas de la page, ou cliquez sur le micro pour la dire à voix haute.
  Vous pouvez aussi partir d'un exemple :</p>
</div>""", unsafe_allow_html=True)
    st.pills("Exemples", SUGGESTIONS, key="suggestion", on_change=pick_suggestion, label_visibility="collapsed")
    with st.expander("Voir toutes les questions du jeu de test"):
        for i, q in enumerate(example_questions()):
            if st.button(q, key=f"ex_{i}", type="tertiary"):
                state.pending = {"text": q, "voice": False}
                st.rerun()

for i, msg in enumerate(state.messages):
    if msg["role"] == "user":
        render_user(msg)
    else:
        render_bot(msg, i)


# ---------------------------------------------------------------- input and answer
placeholder = ("Posez votre question, par exemple : quel est le chiffre d'affaires en 2012 ?" if french
               else "Ask your question, e.g. What was the total revenue in 2012?")
entry = st.chat_input(placeholder, accept_audio=True)
if entry is not None:
    audio = getattr(entry, "audio", None)
    text = (getattr(entry, "text", None) if not isinstance(entry, str) else entry) or ""
    if audio is not None:
        data = audio.getvalue()
        digest = hashlib.md5(data).hexdigest()
        if digest != state.last_audio:
            state.last_audio = digest
            state.pending = {"audio": data, "voice": True}
    elif text.strip():
        state.pending = {"text": text.strip(), "voice": False}


def failure(pending: dict, text: str):
    state.messages += [{"role": "user", "text": pending.get("text") or "(question dictée)",
                        "voice": pending["voice"]},
                       {"role": "assistant", "out": {}, "experiment": experiment, "failure": text}]


if state.pending is not None:
    pending, state.pending = state.pending, None
    with st.status("Je réfléchis...", expanded=False) as status:
        try:
            english = None
            if pending.get("audio") is not None:
                status.update(label="J'écoute votre question...")
                from src.speech import transcribe

                res = transcribe(pending["audio"], "question.wav", translate=french,
                                 language=None if french else "en")
                if not res["text"]:
                    raise ValueError("aucune parole reconnue")
                pending["text"] = res["text"]
                english = res["text"]  # already English: transcribed in English or translated by Whisper
            question = pending["text"]
            if english is None:
                if french and re.search(r"[àâçéèêëîïôûùüÿœ]|\b(quel|quelle|quels|combien|le|la|les|des|par)\b",
                                        question.lower()):
                    status.update(label="Je traduis votre question...")
                    english = to_english(question)
                else:
                    english = question
            status.update(label="J'écris la requête DAX" + (" et je l'exécute dans Power BI..." if conn else "..."))
            import src.llm as llm
            llm.max_total_wait = 90  # never leave the page waiting more than ~1.5 min on a busy API
            llm.on_wait = lambda s, _: status.update(
                label=f"Le service du modèle de langage est très sollicité, je réessaie dans {s:.0f} secondes...")
            out = ask(english, experiment, conn)
            state.messages += [{"role": "user", "text": question, "english": english, "voice": pending["voice"]},
                               {"role": "assistant", "out": out, "experiment": experiment, "time": time.time()}]
            status.update(label="C'est prêt.", state="complete")
        except SystemExit as e:  # e.g. daily quota of the LLM API reached
            status.update(label="Un problème est survenu.", state="error")
            failure(pending, "Le service du modèle de langage a atteint sa limite pour aujourd'hui. "
                             f"Réessayez plus tard.\n\n`{str(e)[:200]}`")
        except Exception as e:
            status.update(label="Un problème est survenu.", state="error")
            if "rate limit" in str(e):
                failure(pending, "Le service du modèle de langage est saturé en ce moment (limite de la version "
                                 "gratuite de Groq). Attendez une minute, puis reposez la question.")
            else:
                what = ("je n'ai pas réussi à comprendre l'enregistrement"
                        if pending.get("audio") is not None and not pending.get("text") else "quelque chose s'est mal passé")
                failure(pending, f"Désolé, {what}. Pouvez-vous réessayer ?\n\n`{type(e).__name__}: {str(e)[:200]}`")
    st.rerun()
