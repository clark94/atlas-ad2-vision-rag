# Assistant documentaire NLP et RAG

Le système fragmente et indexe uniquement les documents du projet dans docs/ et, si elle existe, la section metrics de artifacts/sheet_metal/evaluation.json. Une recherche TF-IDF sélectionne les passages les plus proches de la question. Les passages et leurs sources restent visibles à côté de la réponse.

En mode « Recherche documentaire », l'assistant affiche les extraits retrouvés : il s'agit d'une recherche NLP, pas d'une réponse générée. Avec Ollama et le modèle qwen2.5:3b téléchargé, un LLM local rédige une réponse fondée sur ces extraits. Le mode OpenAI API emploie la Responses API avec une clé saisie dans l'interface ou fournie par la variable OPENAI_API_KEY ; la question et les extraits trouvés sont alors envoyés à OpenAI. Les réponses affichent les sources numérotées. Un LLM peut se tromper : vérifier les chiffres dans evaluation.json et ne pas traiter le texte généré comme mesure scientifique.

L'assistant ne reconnaît pas le défaut d'une image par le langage ; c'est le module de vision qui calcule le score et la carte d'anomalie. Il ne contient pas de rapports industriels réels ni de documentation interne Safran.
