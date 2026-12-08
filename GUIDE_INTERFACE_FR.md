# Interface web DAXpilot (texte + voix) : guide de lancement

## 1. Installation (une seule fois)

Dans PowerShell, dans le dossier du projet :

```powershell
.venv\Scripts\activate              # l'environnement Python du projet
pip install -r requirements.txt     # installe aussi streamlit
```

Vérifiez que le fichier `.env` contient votre clé Groq (`NL2DAX_GROQ_API_KEY=...`).
La même clé sert au LLM **et** à la reconnaissance vocale Whisper : rien d'autre à configurer.

## 2. Lancer l'application

1. (Optionnel) Ouvrez votre fichier `.pbix` dans **Power BI Desktop** pour voir les résultats.
2. Lancez :

```powershell
streamlit run app.py
```

3. Le navigateur s'ouvre sur **http://localhost:8501** (sinon, ouvrez cette adresse à la main).
4. Pour arrêter : `Ctrl + C` dans PowerShell.

## 3. Utilisation

La page fonctionne comme une conversation.

- **À l'écrit** : tapez la question dans la barre en bas de la page, puis Entrée. Vous pouvez aussi
  cliquer sur un exemple.
- **À la voix** : cliquez sur le micro dans la même barre, parlez, puis cliquez à nouveau pour envoyer.
  La première fois, le navigateur demande l'autorisation d'utiliser le micro : acceptez.
- **Langue** (barre de gauche) : en *Français*, la question est traduite en anglais (par Whisper pour la
  voix, par le LLM pour le texte), car la couche NLP travaille en anglais. La traduction est affichée
  sous la question (« compris comme : ... »).
- **Mode** : *Complet* (par défaut) = couche NLP + bibliothèque + auto-correction. Les autres modes
  servent à comparer pendant la démo (*LLM seul* = sans aide).

La réponse est écrite comme une phrase, avec la valeur, le tableau ou le graphique. En dessous :
« Voir la requête DAX » (téléchargeable) et « Comment j'ai trouvé la réponse » (raisonnement du LLM,
ce que la couche NLP a repéré, colonnes retenues par le schema linking, essais d'auto-correction).

**Sans Power BI ouvert**, l'application fonctionne quand même : elle affiche seulement la requête DAX.
Après avoir ouvert le `.pbix`, cliquez sur **Reconnecter** dans la barre de gauche.

## 4. Lien avec le cours

- **Whisper** = Transformer encodeur-décodeur (Seq2Seq, chapitres III et IV) entraîné sur 680 000 h
  d'audio, multitâche : transcription (`whisper-large-v3-turbo`) et traduction vers l'anglais
  (`whisper-large-v3`).
- Le texte obtenu passe ensuite par la couche NLP (spaCy, BM25, embeddings, RRF) puis par le LLM
  génératif : toute la chaîne voix → texte → DAX → résultat est visible dans la page.

## 5. Problèmes fréquents

| Message | Solution |
|---|---|
| `streamlit` n'est pas reconnu | activez l'environnement (`.venv\Scripts\activate`) puis `pip install streamlit` |
| Le micro ne s'affiche pas | mettez à jour Streamlit : `pip install -U streamlit` (version 1.52 ou plus) |
| Le navigateur bloque le micro | utilisez bien `http://localhost:8501` (pas l'adresse réseau), et autorisez le micro |
| Power BI non connecté | ouvrez le `.pbix`, puis **Reconnecter Power BI** |
| Couche NLP indisponible | `python -m spacy download en_core_web_sm` ; la 1re fois il faut Internet pour télécharger le modèle d'embeddings |
| Daily quota reached | quota gratuit Groq atteint : réessayez plus tard (les réponses déjà obtenues sont en cache) |
