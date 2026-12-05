# NEUROQUEST × NOESIS-Trace : quelles vidéos enregistrer pour que NOESIS apprenne le plus vite ?

**Question.** On recrute de nouveaux participants, et chacun ne peut regarder que 15 vidéos. Si on choisit ces
vidéos *avant* l'enregistrement, NOESIS-Trace apprend-il plus vite que si on les tire au hasard ?

**Simulation rétrospective, chaque fois dans le même job HABS, après NOESIS.**

1. NOESIS extrait ses 396 traces, comme d'habitude (`noesis_trace`, inchangé).
2. Pour chacun des 4 plis de test, les 76 personnes du pli servent au test. Les 228 autres arrivent une par une,
   dans un ordre tiré au sort.
3. Pour chaque arrivant, une stratégie choisit 15 vidéos parmi celles qu'il a réellement vues. Elle n'utilise que
   les essais déjà enregistrés.
4. Tous les 12 arrivants, la ridge de NOESIS est réentraînée et on mesure son **AUC par sujet** sur des personnes
   ET des thèmes jamais vus. C'est le protocole de NOESIS : 4 plis × 4 groupes de thèmes, tirage 0.

La ridge est réentraînée à partir de sommes suffisantes. Un test vérifie que le résultat est identique à
`noesis_trace.modele.cross_fit`.

**Stratégies.**

| Stratégie | Ce qu'elle choisit |
|---|---|
| `hasard` | des vidéos au hasard (référence) |
| `couverture` | les thèmes, puis les vidéos, les moins enregistrés |
| `polarisation` | les vidéos dont la note moyenne est la plus loin de 5 |
| `désaccord` | les vidéos sur lesquelles les notes divergent le plus |
| `information` | les vidéos qui apportent le plus d'information à la ridge (critère D-optimal) |

**Règle de décision, écrite avant le calcul.**
- Pour chaque stratégie et chaque cible, on compare l'AULC (la moyenne de l'AUC sur la courbe) à celle du hasard,
  différence appariée par ordre d'arrivée, sur 20 ordres.
- La stratégie est retenue si l'IC95 de la différence est > 0 et si p (Wilcoxon) < 0,05 après correction de Holm
  sur les 8 comparaisons.
- La stratégie retenue fournit l'ordre recommandé des vidéos.
- Si aucune n'est retenue, la figure montre la meilleure en l'indiquant « non significatif ».

**Sorties** (`out/<job>/neuroquest/`) :
- `neuroquest_vs_hasard.png` : la courbe NEUROQUEST contre hasard, avec bande IC95 ;
- `toutes_strategies.png` ;
- `results.json`, `curves.csv` ;
- `videos_recommandees_<cible>.tsv`, seulement si la règle retient une stratégie.

**Limites.**
- Simulation rétrospective : on ne choisit que parmi des vidéos réellement vues.
- Les traces « foule » et la normalisation par personne utilisent tous les essais physiologiques, sans aucune note.
- Tirage 0 seulement ; K = 15 fixé sans étude.

Local, sur les sorties d'un job : `python -m neuroquest_acq --run-dir <dossier> --quick`

**Coupure du serveur.**
- Chaque simulation terminée est écrite immédiatement dans `neuroquest/curves_partial.csv`, et l'écriture est forcée
  sur disque.
- Une ligne tronquée ou une courbe incomplète est ignorée à la relecture.
- Au-delà de `NEUROQUEST_BUDGET_MIN` (50 min par défaut), le job s'arrête proprement et écrit `statut.json`.
- Pour finir, télécharger le dossier du job, puis lancer `python -m neuroquest_acq --run-dir <dossier>`. Les
  simulations déjà faites sont sautées, et le résultat est identique à celui d'un run sans coupure (vérifié : coupure
  brutale en plein calcul, puis reprise).
- Un *nouveau* job HABS repart de zéro, car son dossier de sortie est neuf.
