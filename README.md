# ATLAS AD 2 — Vision + NLP/RAG

Projet personnel indépendant sur MVTec AD 2, catégorie Sheet Metal. Inspection visuelle PyTorch, exploration de mesures Streamlit et assistant documentaire NLP/RAG avec génération locale facultative via Ollama. Aucune affiliation à Safran.AI ou MVTec.

## Données

Téléchargement officiel : https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2/downloads . Cette livraison portable inclut dans `data/sheet_metal/` toutes les images de train, validation et test_public et tous les masques publics. Les images ont été redimensionnées en 256 × 256 et enregistrées en JPEG ; les masques ont été redimensionnés par plus proche voisin en PNG. Les jeux test_private et test_private_mixed ne sont pas inclus car leur vérité terrain est privée et leur analyse locale n’entre pas dans le protocole proposé. Les métriques mesurent cette version dérivée, sans être comparables aux scores officiels haute résolution. Pour les données originales, télécharger Sheet Metal sur le site officiel et remplacer le dossier data/sheet_metal/. Source et licence CC BY-NC-SA 4.0 dans `docs/donnees_et_licence.md`. Ne pas publier `data/` sur GitHub.

## Démarrage avec Docker Desktop

Depuis le dossier décompressé :

```bash
docker compose build
docker compose run --rm lab python -m scripts.run train --data data --category sheet_metal
docker compose run --rm lab python -m scripts.run evaluate --data data --category sheet_metal
docker compose up -d
```

Ouvrir http://localhost:8503 . Pour la génération RAG locale avec Ollama, lancer séparément `docker compose --profile local-llm up -d` puis `docker compose exec ollama ollama pull qwen2.5:3b`. L'interface reste utilisable sans Ollama : recherche NLP et génération OpenAI optionnelle. L'entraînement et l'évaluation sur CPU prennent du temps. Les poids ResNet18 sont téléchargés lors de `docker compose build`.

Pour OpenAI, sélectionner « OpenAI API » dans l'interface et saisir la clé dans le champ masqué. Ne jamais coller la clé dans le code, le README ni sur GitHub. Une clé de la plateforme API est nécessaire ; un abonnement ChatGPT ne suffit pas à lui seul. La question et les extraits retrouvés sont envoyés à OpenAI à chaque demande ; la tarification de l'API s'applique. Le modèle par défaut est `gpt-4.1-mini` et peut être configuré avec `OPENAI_MODEL`.

## Démarrage Python sans Docker

Avec Python 3.11 : créer un environnement virtuel, installer `requirements.txt`, puis :

```bash
python -m scripts.run train --data data --category sheet_metal
python -m scripts.run evaluate --data data --category sheet_metal
streamlit run app/main.py
```

Pour la génération RAG hors Docker, démarrer Ollama et le modèle `qwen2.5:3b`, puis définir `OLLAMA_URL=http://localhost:11434`. Les modèles, poids et résultats ne sont pas pré-calculés dans le ZIP.

## Interprétation et publication

La baseline utilise les caractéristiques d'une ResNet18 pré-entraînée et les distances aux patches normaux. Le test public donne une estimation locale ; les résultats du test privé ne peuvent être obtenus que via le serveur officiel MVTec. Ne pas annoncer de performance tant que l'expérience n'a pas été exécutée. Le RAG répond sur les documents et métriques du projet ; il n'est pas un classificateur d'images.
