# ATLAS AD 2 — Inspection visuelle et assistant documentaire NLP/RAG

**ATLAS AD 2** est une application de détection et de localisation d’anomalies visuelles sur la catégorie **Sheet Metal** du jeu de données **MVTec AD 2**.

Le projet associe une méthode de vision par ordinateur utilisant PyTorch, une interface Streamlit et un assistant documentaire permettant d’interroger le protocole et les résultats expérimentaux.

🌐 **[Accéder à la démonstration en ligne](https://atlas-ad2-vision-rag-y62jfyjabtzmxhrsccjevz.streamlit.app/)**  
💻 **[Consulter le code source](https://github.com/clark94/atlas-ad2-vision-rag)**

Projet personnel indépendant.

## Fonctionnalités

- Analyse d’une image importée au format JPG ou PNG.
- Calcul d’un score d’anomalie et affichage d’une carte de localisation.
- Comparaison du score à un seuil établi sur les images normales de validation.
- Consultation des métriques et des résultats du test public.
- Recherche documentaire TF-IDF avec affichage des passages sources.
- Génération facultative de réponses avec OpenAI ou, en local, Ollama.

Le module de vision analyse les images. L’assistant documentaire explique la méthode et les résultats ; il ne remplace pas le détecteur d’anomalies.

## Utiliser la démonstration

1. Ouvrir la démonstration en ligne.
2. Dans **Inspection**, importer une image de pièce métallique.
3. Examiner le score, la carte de localisation et les limites indiquées.
4. Consulter les résultats dans **Évaluation**.
5. Dans **Assistant NLP / RAG**, poser une question sur le protocole ou les métriques.

La carte d’anomalie est normalisée séparément pour chaque image. Ses couleurs ne permettent donc pas de comparer directement la gravité de deux défauts.

Le mode **Recherche documentaire** ne nécessite aucune clé API. Le service Ollama de l’installation Docker locale n’est pas accessible depuis la démonstration Streamlit Cloud.

## Méthode

La méthode de référence repose sur :

1. Une **ResNet18 pré-entraînée sur ImageNet**, utilisée comme extracteur de caractéristiques avec poids figés.
2. Une mémoire de patches construite à partir d’images normales.
3. Une recherche du plus proche voisin pour calculer les distances aux patches de référence.
4. Un score global et une carte spatiale des distances.

L’apprentissage construit la mémoire de référence : il ne correspond pas à un réentraînement complet de ResNet18.

Le seuil exploratoire correspond au **95e percentile des scores des images normales de validation**. Il n’est pas ajusté à partir des étiquettes du test.

## Résultats expérimentaux

L’exécution locale a utilisé :

- **137 images normales d’apprentissage** ;
- **12 000 patches** dans la mémoire de référence ;
- **19 images normales de validation** ;
- **114 images de test public**, dont 24 normales et 90 anormales ;
- une graine aléatoire fixée à **42**.

| Indicateur | Résultat |
|---|---:|
| AUROC image | 0,591 |
| Average Precision image | 0,871 |
| AUROC pixel | 0,775 |
| Seuil au 95e percentile de validation | 2,7002 |
| Taux de faux positifs sur les 24 images normales du test, à ce seuil | 0,0 % |

L’Average Precision ne représente pas un pourcentage de prédictions correctes. L’AUROC image de 0,591 indique une capacité de séparation encore limitée.

L’absence de faux positifs sur 24 images normales ne suffit pas à valider le seuil : le taux de détection des anomalies à ce même seuil doit également être étudié.

L’AUROC pixel est calculée sur un sous-échantillonnage des pixels. Ces résultats constituent une référence locale et ne sont pas directement comparables au benchmark officiel.

## Données et protocole

Source : **MVTec AD 2**, catégorie **Sheet Metal**.

[Accéder au téléchargement officiel](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2/downloads)

La livraison portable contient les images d’apprentissage, de validation et de test public ainsi que les masques publics dans `data/sheet_metal/`.

Prétraitements appliqués :

- images redimensionnées en **256 × 256 pixels**, puis enregistrées en JPEG ;
- masques redimensionnés au plus proche voisin, puis enregistrés en PNG.

Les ensembles `test_private` et `test_private_mixed` ne sont pas utilisés. Aucun résultat n’est revendiqué sur ces ensembles.

### Archive portable et dépôt GitHub

- **Archive portable :** les données dérivées sont incluses.
- **Dépôt GitHub :** le dossier `data/` est exclu. Les données doivent être récupérées séparément pour reproduire l’apprentissage et l’évaluation.
- **Démonstration hébergée :** la mémoire entraînée et les résultats enregistrés permettent l’inférence et la consultation des métriques sans embarquer le jeu complet d’images.

Pour reproduire les chiffres présentés, utiliser le même instantané de données et les mêmes prétraitements. Remplacer les images par les originaux haute résolution ne reproduira pas nécessairement ces résultats.

Voir [Données et licence](docs/donnees_et_licence.md) pour la provenance et les conditions d’utilisation.

## Architecture

```text
Images
  → Caractéristiques ResNet18
  → Comparaison aux patches normaux
  → Score et carte d’anomalie
  → Interface Streamlit

Documentation et résultats
  → Recherche TF-IDF
  → Passages sources
  → Réponse documentaire ou génération facultative
```

### Technologies

| Domaine | Technologies |
|---|---|
| Vision par ordinateur | Python, PyTorch, torchvision, ResNet18 |
| Recherche de voisins et métriques | scikit-learn, NumPy, joblib |
| Interface et visualisation | Streamlit, Plotly, HTML, CSS, JavaScript |
| Recherche documentaire | TF-IDF |
| Génération facultative | API OpenAI, Ollama |
| Exécution et publication | Docker Compose, GitHub, Streamlit Community Cloud |

## Installation locale avec Docker

### Prérequis

- Docker Desktop installé et démarré.
- Une connexion Internet pour la construction initiale.
- Les données présentes dans `data/sheet_metal/` pour entraîner et évaluer.

Depuis le dossier contenant `compose.yaml`, vérifier que le service `lab` inclut :

```yaml
environment:
  PYTHONPATH: /workspace
```

Conserver les autres variables déjà présentes sous `environment:`.

### 1. Construire l’image

```bash
docker compose build
```

Les dépendances et les poids pré-entraînés sont téléchargés lors de la construction initiale.

### 2. Construire la mémoire de référence

```bash
docker compose run --rm lab python -m scripts.run train --data data --category sheet_metal
```

Attendre la fin avant de poursuivre.

### 3. Évaluer

```bash
docker compose run --rm lab python -m scripts.run evaluate --data data --category sheet_metal
```

### 4. Démarrer l’application

```bash
docker compose up -d lab
```

Ouvrir **http://localhost:8503**.

Si les artefacts entraînés et les résultats sont déjà présents, il est possible de démarrer directement l’interface sans refaire l’apprentissage.

### Journaux et arrêt

```bash
docker compose logs --tail 80 lab
```

```bash
docker compose --profile local-llm down
```

Les fichiers générés sont conservés dans le dossier local `artifacts/`.

## Exécution sans Docker — Windows

Avec Python 3.11, depuis la racine du projet :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Pour entraîner et évaluer si nécessaire :

```powershell
.\.venv\Scripts\python.exe -m scripts.run train --data data --category sheet_metal
.\.venv\Scripts\python.exe -m scripts.run evaluate --data data --category sheet_metal
```

Lancer l’interface :

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Ouvrir l’adresse affichée dans le terminal, généralement **http://localhost:8501**.

## Configuration de l’assistant

### Recherche documentaire

Le mode de recherche TF-IDF fonctionne sans service de génération ni clé API. Les passages retrouvés sont affichés pour permettre leur vérification.

### Ollama — installation locale

```bash
docker compose --profile local-llm up -d
docker compose exec ollama ollama pull qwen2.5:3b
```

Le modèle configuré est `qwen2.5:3b`. Son téléchargement et son exécution nécessitent des ressources supplémentaires.

Hors Docker, démarrer Ollama et définir `OLLAMA_URL` sur :

```text
http://localhost:11434
```

### OpenAI — génération facultative

Dans l’interface, sélectionner **OpenAI API**, puis saisir la clé dans le champ masqué.

- Le modèle configuré par défaut est `gpt-4.1-mini`.
- Une clé et un accès API compatibles sont nécessaires.
- Un abonnement ChatGPT ne couvre pas les appels API.
- La question et les extraits retrouvés sont transmis au fournisseur.
- Des frais peuvent s’appliquer.

Ne jamais publier de clé dans le code, les captures d’écran ou le dépôt GitHub. Utiliser uniquement des documents autorisés.

## Déploiement Streamlit

Le point d’entrée pour Streamlit Community Cloud est :

```text
streamlit_app.py
```

Les dépendances sont définies dans `requirements.txt`.

L’inférence et la consultation des résultats utilisent :

```text
artifacts/sheet_metal/neighbors.joblib
artifacts/sheet_metal/metadata.json
artifacts/sheet_metal/evaluation.json
```

Docker Compose sert à l’exécution locale ; il n’est pas utilisé pour lancer l’application sur Streamlit Community Cloud.

Charger uniquement des fichiers `joblib` provenant d’une source de confiance.

## Limites

- Méthode de référence évaluée sur une seule catégorie.
- Images redimensionnées pouvant perdre des détails utiles.
- Test public limité, sans validation industrielle.
- Score de distance non assimilable à une probabilité de défaut.
- Absence d’évaluation officielle sur les ensembles privés.
- Réponses générées à vérifier à partir des sources.
- Temps de réponse dépendant des ressources disponibles.

Ce projet démontre une chaîne expérimentale de vision et de recherche documentaire. Il ne constitue pas un système de contrôle qualité validé pour la production.

## Documentation

- [Protocole expérimental](docs/protocole.md)
- [Assistant documentaire](docs/assistant.md)
- [Données et licence](docs/donnees_et_licence.md)

## Auteur

**MAMPOUYA CLARK Chancy Loïc Franlly**  
Master 2 SISE — Université Lumière Lyon 2

[Profil GitHub](https://github.com/clark94)
