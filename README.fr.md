<div align="center">

# DAXpilot

**Des questions métier aux requêtes DAX validées.**

<p align="center">
  <a href="./README.md">🇬🇧 English</a> ·
  <a href="./README.fr.md"><strong>🇫🇷 Français</strong></a>
</p>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)]()
[![Power BI](https://img.shields.io/badge/Power%20BI-DAX%20%2B%20ADOMD.NET-F2C811)]()
[![SQL Server](https://img.shields.io/badge/SQL%20Server-2025-CC2927)]()
[![spaCy](https://img.shields.io/badge/spaCy-NLP-09A3D5?logo=spacy&logoColor=white)]()
[![Embeddings](https://img.shields.io/badge/Embeddings-bge--small--en--v1.5-FFD21E?logo=huggingface&logoColor=black)]()
[![Retrieval](https://img.shields.io/badge/Retrieval-BM25%20%2B%20RRF-6E40C9)]()
[![LLM](https://img.shields.io/badge/LLM-gpt--oss--20b%20sur%20Groq-F55036)]()
[![Whisper](https://img.shields.io/badge/Voix-Whisper-412991)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-Routeur%20RRF-EE4C2C?logo=pytorch&logoColor=white)]()
[![Streamlit](https://img.shields.io/badge/Streamlit-Interface%20web-FF4B4B?logo=streamlit&logoColor=white)]()

</div>

Transformer une question métier écrite en langage courant (tapée ou dite, en anglais ou en français) en **requête DAX** sur un modèle Power BI, l'exécuter, et **mesurer le taux de réponses justes**.

📄 **Rapport du projet** : [rapport_DAXpilot.pdf](docs/rapport_DAXpilot.pdf) (problématique, architecture, tests et résultats).

![Interface web de DAXpilot : une question en français et sa réponse sous forme de graphique](docs/demo_answer.jpg)

## ✨ Points clés

- **93 %** de réponses justes sur tout l'entrepôt de 26 tables (69 questions), contre 78 % pour un LLM qui reçoit le modèle complet
- **96 %** sur les questions piégées (relations inactives, bonne table de faits parmi 10, questions à refuser), contre 62 %
- Un **prompt 3 fois plus court** et des réponses **4 fois plus rapides** grâce au schema linking (4 543 → 1 432 tokens, 23 s → 5 s)
- Des questions **écrites ou dictées**, en anglais ou en français (Whisper)
- Chaque réponse **vérifiée automatiquement** par rapport au résultat d'une requête SQL de référence

## 📑 Sommaire

- [1. Le problème](#1-le-problème)
- [2. L'approche](#2-lapproche)
- [3. Données](#3-données)
- [4. Démarrage rapide](#4-démarrage-rapide)
  - [4.1 Installation (Windows)](#41-installation-windows)
  - [4.2 Exécution](#42-exécution)
  - [4.3 Interface web (texte ou voix)](#43-interface-web-texte-ou-voix)
- [5. Résultats](#5-résultats)
  - [5.1 Couche TALN seule (sans LLM)](#51-couche-taln-seule-sans-llm)
  - [5.2 Fusion des classements (RRF)](#52-fusion-des-classements-rrf)
  - [5.3 De bout en bout (pipeline)](#53-de-bout-en-bout-pipeline)
- [6. Limites et prochaines étapes](#6-limites-et-prochaines-étapes)
- [7. Structure du projet](#7-structure-du-projet)
- [8. Équipe, remerciements et licence](#8-équipe-remerciements-et-licence)

---

## 1. Le problème

Les LLM connaissent la syntaxe DAX, mais pas votre modèle de données. Sur un vrai modèle, ils inventent des noms de tables, choisissent la mauvaise relation ou la mauvaise définition métier, et peuvent renvoyer une requête qui s'exécute mais donne un **faux chiffre**. En informatique décisionnelle, un faux chiffre qui semble juste est le pire résultat.

## 2. L'approche

Une chaîne de traitement déterministe et générique (aucun nom de table n'est codé en dur dans le code Python) :

```
Modèle ──────► 1. Fiche du modèle lue depuis le .pbix (tables, colonnes, valeurs d'exemple,
Power BI          relations actives/inactives, table de dates, mesures existantes)
                        │
Question ─────► 2. Couche TALN (sans LLM)
                   a. Cadre de la question : lemmes et étiquettes spaCy + règles → années, dates,
                      fiscal/civil, classement (« top 5 », « highest »), rôle de date (« shipped » →
                      relation vers la date d'expédition), valeurs reliées aux colonnes par
                      correspondance exacte ou approchée (« France », « red », « Bikes »)
                   b. Concepts métier d'un petit glossaire (« salesperson » → DimEmployee,
                      « employees » → lignes actuelles seulement), hiérarchies (comptes parent/enfant)
                   c. Schema linking : BM25 sur les lemmes + embeddings de phrases (bi-encodeur),
                      fusionnés par RRF → seules les colonnes, relations et mesures utiles vont dans le prompt
                   d. Table de faits principale (10 dans le modèle complet) : nommée dans la question,
                      atteinte par une valeur reconnue, ou majoritaire parmi les colonnes retrouvées → ses rôles de date seulement
                        │
                3. Prompt = fiche ciblée + cadre de la question (+ bibliothèque de mesures validées)
                        │
                4. Le LLM répond en JSON : un court plan + la requête DAX (ou un refus)
                        │
                5. Requête exécutée sur le modèle Power BI ouvert. En cas d'erreur ou de résultat vide,
                   le message revient au LLM pour une requête corrigée (auto-correction, au plus N tours)
                        │
                6. Résultat comparé au résultat SQL de référence
```

**Expériences** (ablation, `config/settings.yaml`) :

| Expérience  | Bibliothèque | Fiche du modèle | Cadre de la question | Auto-correction |
|-------------|--------------|-----------------|----------------------|-----------------|
| `baseline`  | non          | complète        | non                  | non             |
| `library`   | oui          | complète        | non                  | non             |
| `nlp`       | oui          | ciblée          | oui                  | non             |
| `nlp_retry` | oui          | ciblée          | oui                  | 2 tours         |

La couche TALN est aussi évaluée seule, sans aucun appel au LLM : rappel@k du schema linking pour
la recherche BM25, dense et hybride, et exactitude des valeurs, années, drapeau fiscal et rôle de date
extraits. La vérité terrain est extraite automatiquement de la requête SQL de référence de chaque question.

## 3. Données

- **AdventureWorksDW2025** (entrepôt de données d'exemple de Microsoft), restauré sur **SQL Server 2025 (Developer)**.
- Deux périmètres du même `.pbix`, choisis avec `model.scope` dans `config/settings.yaml` ou la
  variable d'environnement `NL2DAX_SCOPE`. Chaque périmètre a sa propre fiche du modèle, son évaluation
  TALN et son dossier de résultats.

| Périmètre | Tables | Colonnes | Relations | Jeu de test |
|-----------|--------|----------|-----------|-------------|
| `internet` (par défaut) | 8 : le schéma en étoile des ventes Internet (`FactInternetSales`, `DimDate`, `DimProduct`, `DimProductSubcategory`, `DimProductCategory`, `DimCustomer`, `DimGeography`, `DimSalesTerritory`) | 108 | 10 | `data/questions.yaml` : 30 questions (26 à répondre, 4 à refuser) |
| `full` | 26 : tout l'entrepôt, 10 tables de faits (ventes Internet et revendeurs, motifs de vente, quotas, finance, taux de change, centre d'appels, stocks, enquêtes, descriptions de produits) | 271 | 43 | 30 questions + `data/questions_full.yaml` : 69 questions (63 à répondre, 6 à refuser) |

- Ventes Internet du 29/12/2010 au 28/01/2014 (60 398 lignes). 2010 et 2014 sont des années partielles.
- Pièges intégrés : relations de date inactives (dates d'expédition et d'échéance), années partielles,
  périodes fiscales ou civiles, questions hors du modèle. Dans le modèle complet, chaque nouvelle question
  nomme son piège (`trap:`) : la bonne table de faits parmi 10 (14 questions), un chemin de relation
  inactif, plusieurs-à-plusieurs ou hiérarchique (14), une colonne trompeuse (5),
  des lignes délicates comme l'historique des employés (2), des questions plausibles mais hors du modèle (6).
  Les 4 questions à refuser sur le modèle Internet (chiffre d'affaires revendeurs, budget, bénéfice
  revendeurs, employés) admettent alors une réponse.

## 4. Démarrage rapide

Tout tourne sous Windows, avec SQL Server et Power BI Desktop sur la même machine.

### 4.1 Installation (Windows)

**Prérequis :** SQL Server avec AdventureWorksDW2025 restauré, Power BI Desktop, Python 3.10+, le pilote ODBC pour SQL Server (à vérifier avec `Get-OdbcDriver` dans PowerShell, version 17 ou 18), une clé API Groq gratuite (console.groq.com).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # la version CPU suffit
pip install -r requirements.txt
python -m spacy download en_core_web_sm
copy .env.example .env        # puis mettre votre clé Groq dans .env
```

Vérifier `config/settings.yaml` (nom du serveur, version du pilote ODBC, nom du modèle).

**Modèle Power BI :** importer les tables depuis SQL Server (mode Import), marquer `DimDate` comme table
de dates sur `FullDateAlternateKey`, enregistrer le `.pbix`. Le garder ouvert dans Power BI Desktop pour les
étapes 3 et 6 : la fiche du modèle est lue directement dans le fichier ouvert, il est donc inutile de
recopier à la main les relations ou la table de dates. Vérifier les relations que Power BI ne détecte
pas automatiquement :

- `OrderDateKey -> DimDate[DateKey]` active, `DueDateKey` et `ShipDateKey` inactives, pour
  `FactInternetSales` et `FactResellerSales` (les colonnes de clés, pas les colonnes de dates `OrderDate`) ;
- `FactResellerSales[SalesTerritoryKey] -> DimSalesTerritory` active (et `DimEmployee[SalesTerritoryKey]` inactive) ;
- motifs de vente : Power BI n'a pas de clés composites, donc ajouter la colonne calculée
  `OrderLineKey = [SalesOrderNumber] & "-" & [SalesOrderLineNumber]` à `FactInternetSales` et
  `FactInternetSalesReason`, puis les relier avec la direction de filtrage croisé *Les deux*.

ADOMD.NET (installé avec les outils SQL Server ou DAX Studio) est trouvé automatiquement
(`dax.adomd_dir: auto` choisit la version la plus récente sous `C:\Program Files\Microsoft.NET\ADOMD.NET`).

### 4.2 Exécution

```powershell
python -m src.db                 # 1. tester la connexion SQL Server
python -m src.llm --list-models  # 2. tester la clé du LLM et choisir un modèle
python -m src.extract_model      # 3. construire la fiche du modèle depuis le .pbix ouvert
python -m src.run_reference      # 4. calculer les résultats de référence
python -m src.nlp.evaluate_nlp   # 5. évaluer la couche TALN seule (sans LLM ni Power BI)
python -m src.pipeline           # 6. générer, exécuter sur le .pbix ouvert, auto-corriger et évaluer
python -m src.evaluate           # 7. tableaux de résultats -> results/<modèle>/summary.md
```

Pour le modèle complet, choisir d'abord le périmètre ; tout le reste est identique :

```powershell
$env:NL2DAX_SCOPE = "full"
python -m src.extract_model      # -> data/model_card_full.*
python -m src.nlp.evaluate_nlp   # -> results/nlp_evaluation_full.md
python -m src.pipeline --configs baseline nlp_retry   # -> results/openai_gpt-oss-20b_full/
```

L'étape 6 lance toutes les expériences de `default_experiments`. Pour la restreindre :
`python -m src.pipeline --configs baseline nlp_retry q05 q19`. Chaque résultat est comparé à
`data/gold/<id>.csv` : les noms et l'ordre des colonnes et l'ordre des lignes sont ignorés, les nombres
doivent être égaux à une tolérance relative de 0,01 % près, et les colonnes supplémentaires sont acceptées
si un sous-ensemble des colonnes donne exactement le résultat attendu. Les refus sont également évalués. Nécessite
ADOMD.NET (voir [Installation](#41-installation-windows)).

Pour voir la couche TALN sur une question :

```powershell
python -m src.nlp.entities "What was the revenue of orders shipped in 2012?"
python -m src.nlp.schema_linking "How many units of red products were sold in total?"
```

Les réponses du LLM sont mises en cache dans `.cache/` : une nouvelle exécution ne consomme aucun quota d'API. La trace
complète de chaque requête (prompt, sélection de la couche TALN, chaque tentative et la réponse de
Power BI) est enregistrée à côté, dans un fichier `.json`.

### 4.3 Interface web (texte ou voix)

```powershell
pip install -r requirements.txt   # installe aussi streamlit
streamlit run app.py              # ouvre http://localhost:8501
```

Posez une question en la tapant, en choisissant une question du jeu de test, ou en **parlant** dans le
micro. La reconnaissance vocale utilise **Whisper** (Transformer encodeur-décodeur) sur Groq, avec la même
clé API que le LLM : `whisper-large-v3-turbo` transcrit une question en anglais, `whisper-large-v3` traduit
directement une question en français vers l'anglais (la couche TALN travaille en anglais). Une question
tapée en français est traduite par le LLM. La question passe ensuite par le même pipeline
(`src/assistant.py` réutilise `src/pipeline.py`) ; la page affiche le plan, la requête DAX, ce que la couche
TALN a sélectionné, chaque tour d'auto-correction et le résultat (tableau, graphique ou valeur unique)
quand le `.pbix` est ouvert dans Power BI Desktop. Sans Power BI, la page affiche quand même la requête
générée. Paramètres : section `speech` de `config/settings.yaml`. Guide en français : `GUIDE_INTERFACE_FR.md`.

« Comment j'ai trouvé la réponse » ouvre la trace d'une réponse : le plan du LLM, ce que la couche TALN a
trouvé dans la question, les 15 colonnes retenues par le schema linking et les mesures de la bibliothèque utilisées.

![La trace d'une réponse : plan, analyse de la question, colonnes et mesures retrouvées](docs/demo_explanation.jpg)

## 5. Résultats

### 5.1 Couche TALN seule (sans LLM)

Commande : `python -m src.nlp.evaluate_nlp`.

Recall@15 = part des colonnes nécessaires à une question qui figurent parmi les 15 colonnes données au LLM.
Fusion par défaut : RRF à poids égaux (`rrf_mode: static_equal`), choisie après comparaison des trois modes ci-dessous.

| | Périmètre Internet | Modèle complet |
|---|---|---|
| Modèle | 8 tables, 1 table de faits, 108 colonnes | 26 tables, 10 tables de faits, 271 colonnes |
| Questions à répondre | 26 | 63 |
| Recall@15, BM25 sur les lemmes | 42 % | 40 % |
| Recall@15, embeddings denses (`bge-small-en-v1.5`) | 62 % | 49 % |
| Recall@15, RRF hybride, poids égaux 0,50 / 0,50 (**par défaut**) | 59 % | 57 % |
| Recall@15, RRF hybride, priorité dense 0,25 / 0,75 | 62 % | 55 % |
| Recall@15, RRF hybride, routeur MLP adaptatif | 58 % | 53 % |
| **Recall@15, hybride + cadre de la question + glossaire** | **100 %** | **99 %** |
| Questions avec toutes leurs colonnes dans le prompt | 100 % | 97 % |
| Valeurs de filtre trouvées / aucune valeur parasite | 100 % / 100 % | 98 % / 100 % |
| Table de faits principale | - (une seule) | 100 % |
| Années / drapeau fiscal / rôle de date | 100 % chacun | 100 % chacun |
| Fiche du modèle + bibliothèque dans le prompt | ~1 900 → ~550 tokens (-71 %) | ~4 300 → ~530 tokens (-88 %) |

Choix du mode de fusion, avec le cadre de la question et le glossaire (ce que le LLM reçoit réellement) :

| Mode | Modèle complet : recall@15 / toutes les colonnes / table de faits | Modèle Internet | Surcoût en temps |
|------|-------------------------------------------------------------------|-----------------|---------------|
| `static` (0,25 / 0,75) | 98 % / 94 % / 98 % | 100 % | aucun |
| `static_equal` (0,50 / 0,50) | **99 % / 97 % / 100 %** | 100 % | aucun |
| `adaptive_2b` (routeur MLP) | **99 %** / 95 % / **100 %** | 100 % | +0,3 ms par question, +2,8 s pour charger PyTorch et le routeur au démarrage |

Le routeur fait jeu égal avec les poids égaux, mais demande un modèle entraîné et PyTorch au démarrage :
les poids égaux sont donc le réglage par défaut ; le routeur reste disponible avec `--rrf-mode adaptive_2b`.

Détails : `results/nlp_evaluation.md` et `results/nlp_evaluation_full.md`.

Enseignements :
- La recherche seule se dégrade quand le modèle grandit (rappel dense 62 % → 49 %), et échoue de toute
  façon sur le vocabulaire métier : les noms de colonnes (`SalesAmount`) n'ont aucun mot commun avec
  « revenue ». Ce qui comble l'écart, c'est la connaissance du domaine : les valeurs trouvées dans la
  question, la bibliothèque de mesures et le glossaire.
- Les meilleurs poids de fusion dépendent du modèle : la priorité dense gagne en recherche seule sur le
  modèle Internet (62 % contre 59 %), les poids égaux gagnent sur le modèle complet (57 % contre 55 %).
  Une fois le cadre de la question et le glossaire ajoutés, les écarts se réduisent à une ou deux questions sur 63.
- Le modèle a triplé, le prompt n'a pas grossi : c'est le schema linking qui rend un grand modèle
  utilisable avec une petite fenêtre de contexte (l'offre gratuite de Groq permet 8 000 tokens par minute).
- Le modèle complet a révélé des problèmes que le petit masquait, désormais corrigés : « revenue »,
  « customers », « units » étaient reliés comme des *valeurs* (`DimAccount[AccountType] = 'Revenue'`...)
  dans environ 19 questions sur 26, et les indications de date mélangeaient ventes Internet et revendeurs.
  Un mot qui nomme une table ou une colonne n'est plus lu comme une valeur, et seuls les rôles de date de
  la table de faits principale sont présentés au LLM.
- Ces chiffres sont mesurés sur les questions pour lesquelles la bibliothèque et le glossaire ont été
  écrits : ils sont donc optimistes.

### 5.2 Fusion des classements (RRF)

Étude complète : [results/ablation_adaptive_rrf.md](results/ablation_adaptive_rrf.md).

La fusion par défaut donne le même poids à BM25 et à la recherche dense. Nous avons aussi testé une
priorité dense (0,25 / 0,75) et un petit routeur MLP (50,5 k paramètres, entraîné sur 480 questions
synthétiques sans fuite vers le jeu de test) qui prédit les poids pour chaque question.

- Le routeur apprend un vrai signal : il choisit le bon retriever dominant dans **73 %** des cas en
  validation croisée à 5 plis, contre 63 % pour la classe majoritaire.
- Il ne bat pas une pondération fixe : en recherche seule, la priorité dense l'emporte sur le modèle
  Internet (62,5 % contre 59,3 % de recall@15) et les poids égaux sur le modèle complet (57 % contre 55 %).
- Une fois le cadre de la question et le glossaire ajoutés, toutes les variantes convergent (98–99 % de recall@15).

Les poids égaux restent le réglage par défaut (aucune dépendance ni temps de chargement en plus) ; le
routeur reste disponible avec `--rrf-mode adaptive_2b`.

### 5.3 De bout en bout (pipeline)

`openai/gpt-oss-20b` sur Groq, température 0, 30 questions (26 à répondre, 4 à refuser), exécutées sur le
modèle Power BI ouvert (`results/openai_gpt-oss-20b/summary.md`) :

| Expérience  | Réponses justes | DAX justes | Refus corrects | Tokens du prompt (moy.) |
|-------------|-----------------|------------|----------------|-------------------------|
| `baseline`  | 77 % (23/30)    | 77 % (20/26) | 3/4          | 1 952                   |
| `library`   | 87 % (26/30)    | 85 % (22/26) | 4/4          | 2 635                   |
| `nlp`       | 87 % (26/30)    | 88 % (23/26) | 3/4          | 1 267                   |
| `nlp_retry` | **90 % (27/30)** | **92 % (24/26)** | 3/4      | 1 531                   |

- La bibliothèque de mesures et la couche TALN apportent le gain principal par rapport à `baseline` (+10 à +13 points).
- La couche TALN atteint la même exactitude DAX que `library`, avec deux fois moins de tokens.
- L'auto-correction répare les requêtes qui échouent dans Power BI.
- Des exécutions avec des prompts légèrement différents ont fait basculer une ou deux questions dans un sens comme dans l'autre :
  sur 30 questions, un écart d'une ou deux questions entre expériences relève du bruit.
- Échecs restants : q27 (trimestres fiscaux) échoue dans toutes les expériences ; q26 (deux rôles de date
  à la fois) est refusée ou donne un résultat vide ; q06 (chiffre d'affaires revendeurs, absent de ce
  modèle) n'est refusée qu'avec la bibliothèque complète.
- q01–q10 ont été réexécutées avec les prompts actuels ; la réexécution de q11–q30 s'est arrêtée sur la
  limite quotidienne de tokens de Groq (200 000 tokens par jour avec l'offre gratuite), leurs résultats
  proviennent donc de l'exécution précédente.

**Modèle complet.** Les 69 questions (63 à répondre, 6 à refuser), même LLM
(`results/openai_gpt-oss-20b_full/summary.md`) :

| Expérience  | Réponses justes | DAX justes | Refus corrects | Réparées par auto-correction | Tokens du prompt (moy.) | Latence (moy.) |
|-------------|-----------------|------------|----------------|------------------------------|-------------------------|----------------|
| `baseline`  | 78 % (54/69)    | 78 % (49/63) | 5/6          | -                            | 4 543                   | 23 s           |
| `nlp_retry` | **93 % (64/69)** | **92 % (58/63)** | **6/6**  | 7                            | 1 432                   | 5 s            |

| Niveau  | `baseline` | `nlp_retry` |
|---------|------------|-------------|
| simple  | 82 %       | 100 %       |
| moyen   | 91 %       | 83 %        |
| piégé   | 62 %       | 96 %        |

- C'est sur les questions piégées que la couche TALN apporte le plus (62 % → 96 %) : bonne table de faits parmi 10, relations
  inactives ou plusieurs-à-plusieurs, colonnes trompeuses, questions impossibles. Le prompt est 3 fois plus
  court et les réponses arrivent 4 fois plus vite.
- L'auto-correction a réparé 7 requêtes.
- `nlp_retry` échoue encore sur 5 questions : f03 (compte les 701 revendeurs de `DimReseller` au lieu des
  489 qui ont commandé en 2013, le piège de la question), f13 (filtre la France par l'adresse du revendeur
  au lieu du territoire de vente), q04 (une référence de mesure mal écrite que 3 essais ne corrigent pas),
  q16 (le filtre sur l'année n'atteint pas le calcul du chiffre d'affaires, d'où un mauvais classement) et
  q26 (refuse de combiner date de commande et date d'expédition).
- Réserve : les entrées du glossaire et les règles du prompt ont été ajoutées après avoir vu les premiers
  échecs sur ces mêmes questions ; `nlp_retry` est donc mesuré sur des questions pour lesquelles il a été réglé.

## 6. Limites et prochaines étapes

**Limites**

- Les jeux de test sont petits (30 questions sur le modèle Internet, 69 sur le modèle complet) : un écart
  d'une ou deux questions entre expériences n'est pas significatif.
- La fiche du modèle décrit sa structure ; la signification métier vient seulement de la bibliothèque de
  mesures et d'un petit glossaire écrit à la main.
- Les questions du modèle complet ont servi à régler le glossaire et les règles du prompt.

**Prochaines étapes**

- Généralisation : le même code sur un second entrepôt (par exemple Contoso), sans modifier le code.
- Classifieur BERT fine-tuné pour écarter les questions hors du modèle avant tout appel au LLM.
- Versions françaises du jeu de test, pour mesurer l'étape de traduction de l'interface.
- Version agentique (le LLM dispose d'outils pour explorer le modèle et tester ses requêtes), à comparer à cette chaîne de traitement.

## 7. Structure du projet

<details>
<summary>Afficher l'arborescence du dépôt</summary>

```
DAXpilot/
├── README.md / README.fr.md        # ce fichier (EN / FR)
├── GUIDE_INTERFACE_FR.md           # lancer et utiliser l'interface web (en français)
├── DAXpilot_architecture.pdf       # schéma d'architecture
├── requirements.txt                # dépendances Python
├── .env.example                    # clé API Groq, à copier dans .env
├── app.py                          # interface web (Streamlit) : question écrite ou dite -> DAX -> résultat
├── .streamlit/config.toml          # apparence de l'interface web
│
├── config/
│   └── settings.yaml               # tout ce qui est propre à l'entrepôt, au LLM et aux expériences
│
├── data/
│   ├── model_card.json / .txt      # structure du modèle, périmètre Internet (générée depuis le .pbix)
│   ├── model_card_full.json / .txt # idem pour le modèle complet (26 tables)
│   ├── library.yaml                # bibliothèque de mesures validées (aussi glossaire des mesures)
│   ├── glossary.yaml               # concepts métier qu'aucun nom de colonne n'exprime (salesperson, headcount...)
│   ├── questions.yaml              # jeu de test : 30 questions avec niveau et SQL de référence
│   ├── questions_full.yaml         # 39 questions supplémentaires pour le modèle complet, chacune avec son piège
│   ├── gold/                       # résultats attendus, calculés à partir du SQL de référence
│   └── synthetic_router_train.jsonl  # 480 questions synthétiques pour entraîner le routeur RRF adaptatif
│
├── src/
│   ├── config.py                   # paramètres, chemins, périmètre (internet / full)
│   ├── db.py                       # connexion SQL Server (résultats de référence)
│   ├── pbi.py                      # connexion au modèle ouvert dans Power BI Desktop (ADOMD.NET)
│   ├── extract_model.py            # construit la fiche du modèle depuis le .pbix
│   ├── run_reference.py            # exécute le SQL de référence -> data/gold/
│   ├── llm.py                      # appel au LLM (Groq ou Ollama), cache disque, relances en cas d'erreur
│   ├── prompts.py                  # construction du prompt et lecture de la réponse JSON
│   ├── pipeline.py                 # TALN -> prompt -> LLM -> Power BI -> auto-correction -> score
│   ├── scoring.py                  # compare un résultat DAX au résultat de référence
│   ├── evaluate.py                 # tableaux de résultats -> results/<modèle>/summary.md
│   ├── benchmark.py                # lance le pipeline pour plusieurs LLM et les compare
│   ├── assistant.py                # répond à une question (utilisé par app.py)
│   ├── speech.py                   # reconnaissance et traduction de la parole avec Whisper (Groq)
│   └── nlp/
│       ├── text.py                 # pipeline spaCy, lemmes, découpage des identifiants
│       ├── entities.py             # cadre de la question : années, dates, classement, rôle de date, valeurs, concepts
│       ├── schema_linking.py       # colonnes et mesures : BM25 + embeddings + RRF pondérée, table de faits principale
│       ├── lexical_features.py     # 6 traits lexicaux d'une question (entrée du routeur)
│       ├── adaptive_router.py      # petit MLP qui prédit les poids RRF par question
│       └── evaluate_nlp.py         # évalue la couche TALN par rapport au SQL de référence (sans LLM)
│
├── scripts/
│   ├── generate_synthetic_router_pairs.py  # construit le jeu d'entraînement du routeur
│   ├── train_rrf_router.py                 # validation croisée à 5 plis et entraînement du routeur
│   └── eval_ablation_adaptive_rrf.py       # compare les variantes de RRF
├── models/
│   └── adaptive_rrf_router.pt      # routeur entraîné
├── tests/
│   └── test_adaptive_rrf.py        # tests des variantes de RRF et des options du pipeline
├── docs/
│   ├── rapport_DAXpilot.pdf        # rapport du projet (en français, 9 pages)
│   └── demo_*.jpg                  # captures de l'interface web
│
└── results/
    ├── nlp_evaluation.md           # couche TALN, périmètre Internet
    ├── nlp_evaluation_full.md      # couche TALN, modèle complet
    ├── ablation_adaptive_rrf.md    # étude d'ablation de la RRF
    ├── openai_gpt-oss-20b/         # exécution de bout en bout, périmètre Internet : requêtes, traces, évaluation, synthèse
    ├── openai_gpt-oss-20b_full/    # exécution de bout en bout, modèle complet
    └── run_*.txt, log.txt          # journaux console des exécutions
```

</details>

## 8. Équipe, remerciements et licence

**Équipe :** Yasmine Abdelhedi, Khalil Zaghla, Emna Kaaniche, 3e année Science des Données à l'ENETCOM (Sfax).
Projet des modules *Traitement automatique du langage* et *IA générative*, encadré par
Nessrine Trabelsi (2026–2027).

**Remerciements :** l'entrepôt de données d'exemple AdventureWorksDW2025 (Microsoft) ; `gpt-oss-20b` et
Whisper, servis par Groq ; `bge-small-en-v1.5` (BAAI) ; spaCy.

**Licence :** projet académique, tous droits réservés aux auteurs.
