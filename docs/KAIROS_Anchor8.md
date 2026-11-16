# KAIROS Anchor 8 avec Gemini ou NVIDIA

`KAIROS_Anchor8.py` remplace le notebook. Il conserve les solveurs
d'argumentation réifiée et de Datalog signé, leurs sept autotests, les corpus
de régression et les corpus réservés à l'évaluation, ainsi que les métriques
appariées et les certificats. Une preuve certifie une décision relative à la
formalisation ; la fidélité de celle-ci au texte reste une question distincte.

Le script importe `~/HABS/graph_curator/agent.py` et appelle sa fonction
`gemini(model, consigne, contenu, schema)` ou `nvidia()`. Le protocole de découverte de
règles physiologiques de cet agent n'est pas exécuté sur les tâches logiques.
Son fichier source reste inchangé. `--agent-path` accepte un autre emplacement.

La clé est lue dans `~/.config/habs/gemini_key`, comme dans l'agent existant
(`--key-file` permet de changer). Elle n'est copiée ni dans le code ni dans
les résultats. Avec Gemini, le modèle par défaut
est `gemini-3.5-flash-lite`, annoncé dans le
[palier gratuit de l'API Google](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.5-flash-lite).
`--model` permet de le changer. La gratuité dépend du palier du projet associé
à la clé et des quotas de Google.

Depuis la racine du dépôt, l'environnement `~/HABS/.venv` contient déjà le SDK
Gemini. Pour un nouvel environnement, installer `requirements-kairos.txt`.
ProofWriter nécessite aussi `datasets` et télécharge son corpus depuis Hugging
Face au premier lancement ; `--no-proofwriter` évite ce téléchargement.

```bash
# Autotests CPU : aucun appel API ni téléchargement.
~/HABS/.venv/bin/python KAIROS_Anchor8.py --self-test

# Premier essai : deux cas Dung, quatre appels Gemini au maximum.
~/HABS/.venv/bin/python KAIROS_Anchor8.py --quick --no-proofwriter --limit 2

# Benchmark complet, y compris ProofWriter.
~/HABS/.venv/bin/python KAIROS_Anchor8.py

# Tests d'intégration sans réseau.
~/HABS/.venv/bin/python -m unittest discover -v
```

NVIDIA est également disponible avec la clé existante
`~/.config/habs/nvidia_key`, sans SDK supplémentaire :

```bash
~/HABS/.venv/bin/python KAIROS_Anchor8.py --provider nvidia
```

Le modèle NVIDIA par défaut est `nvidia/nemotron-3.5-super-vl-120b-a12b`,
comme dans graph_curator. `--model` permet de choisir un autre modèle.
L'adaptateur réutilise `nvidia()` de graph_curator. Celle-ci attend une liste :
le schéma exige une seule réponse, puis l'adaptateur extrait cet objet pour
les solveurs. La température NVIDIA est celle du curateur (1,0). Les bras sont
nommés `Kimi_direct` et `Kimi_formal` ; pour les autres modèles NVIDIA, ils
sont nommés `NVIDIA_direct` et `NVIDIA_formal`. Le fournisseur et le modèle
font partie du hash du run ; les réponses Gemini restent dans leur dossier.
Les quotas ne sont pas déterminés par le script.

Au test du 15 novembre 2026, `moonshotai/kimi-k3` renvoie HTTP 410 et ne figure
plus dans `/v1/models` ; sa
[fiche NVIDIA](https://build.nvidia.com/moonshotai/kimi-k3) indique que
l'endpoint gratuit est retiré. `moonshotai/kimi-k2.6` figure dans le catalogue
accessible avec la clé configurée mais son appel de génération renvoie HTTP 404.

Les bras directs et formalisés utilisent les consignes du
notebook. `KAIROS_reified` et `KAIROS_Horn` résolvent exactement le JSON
enregistré pour le bras formalisé du fournisseur choisi, sans appel supplémentaire et sans accès aux
réponses de référence. L'adaptateur n'ajoute pas de réparation de contenu.
Les schémas conservent leurs champs obligatoires et leurs valeurs autorisées ;
le champ `additionalProperties` est retiré car l'interface `response_schema`
du curateur le rejette avec une erreur HTTP 400.
Le réglage de température et les tentatives API sont ceux de l'agent ;
les résultats ne sont donc pas une reproduction des scores Qwen.

Les résultats vont dans `out/kairos_anchor8/<hash>/` : configuration, corpus,
checkpoints JSONL, prédictions CSV, résumé JSON, figure PNG et archive ZIP.
`--no-plot` désactive la figure. Relancer la même commande reprend les cas
manquants. Le hash distingue le modèle, le code, l'agent et le corpus.
Un échec API interrompt le run en conservant les réponses déjà écrites.
Les réponses JSON invalides pour la tâche restent des abstentions mesurées.

Les appels sont espacés de sept secondes par défaut ; ajuster
`--request-interval` aux limites du compte. `--quick` et `--limit` servent à
vérifier le fonctionnement et ne constituent pas une évaluation complète.
