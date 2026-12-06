# Personnalisation : prévoir le *mélange* d'émotions d'une personne (Youssef El Otmani)

Complément de NOESIS-Trace. NOESIS lit la physiologie **de la foule** pour dire si une vidéo est agréable ou activante, même pour une vidéo jamais vue.
Ici on pose l'autre question : **quand on connaît déjà la vidéo, que gagne-t-on à connaître la personne ?** Et ses signaux du corps (cœur, peau, clignements) servent-ils quand ils sont inhabituels *pour elle* ?

## La question et la cible

Une vidéo déclenche rarement une seule émotion : les participants en citent jusqu'à trois. La cible n'est donc pas une étiquette mais un **mélange** (pourcentages) : les émotions citées, pondérées 1 : ½ : ¼ selon leur rang, puis normalisées.
Score : **KL en nats** entre le mélange déclaré et la prévision (plus bas = mieux), sur les essais après le 20ᵉ de chaque personne. Comparaisons **appariées par participant**, IC 95 % par bootstrap ; règle fixée avant le calcul : l'IC exclut 0 **et** le gain vaut au moins 0,01 nat.

## Le modèle (« agent personnel »)

Un empilement de quelques experts en log-probabilités, entraîné par L-BFGS :
- **prior vidéo** : mélange moyen des *autres* spectateurs de la même vidéo (la personne testée est exclue) ;
- **étalonnage** sur les 20 premiers essais de la personne, **état courant** (écart récent au prior, décroissance 0,9) et **tendance longue** (0,98) ;
- **température** selon la position dans la session et l'expressivité de la personne ;
- des **poids de confiance** qui dépendent du contexte (longueur de l'historique, incertitude du prior, position).

Protocole **prequentiel** : la prévision de l'essai *t* n'utilise que les essais antérieurs de la même personne.
Les signaux du corps entrent comme des **portes** (fréquence cardiaque ≥ 85ᵉ centile *de la personne*, rafale de clignements, sueur ≥ 90ᵉ centile sur un capteur utilisable) : porte fermée = contribution exactement nulle. Les signaux viennent du job `gates/`.

## Protocole sans fuite

Découpage **figé par hachage** (`split.csv`) : 254 personnes en développement (5 plis) et 63 en test, jamais ouvertes avant le gel (le pré-enregistrement écrit 253 en développement : écart d'une personne dont nous n'avons pas retrouvé la cause ; le test, lui, est identique). Pré-enregistrement : [`PREREG.md`](PREREG.md) (v1.0 à v1.6, tous écrits avant l'ouverture du test). Le test a été ouvert **une seule fois** ; `resultats/TEST_OPENED.json` contient les SHA-256 du code qui l'a produit (les cinq fichiers de ce dossier sont identiques à l'octet).

## Résultats

![Test verrouillé](resultats/fig_test.png)

KL moyen par essai (nats, plus bas = mieux) :

| Modèle | Développement (165 personnes, 10 517 essais) | **Test (40 personnes, 2 739 essais)** |
|---|---|---|
| Prior global | 1,977 | 1,998 |
| Prior vidéo seul | 1,039 | 0,977 |
| **Agent personnel** | **0,955** | **0,892** |
| Agent + 3 signaux du corps (test principal) | 0,955 | 0,892 |

- **Connaître la personne aide, et cela se confirme hors échantillon.** Gain de l'agent sur le prior vidéo, moyenne par personne : 0,088 [0,071 ; 0,109] en développement, **0,097 [0,067 ; 0,139]** en test, meilleur pour **38 personnes sur 40**. La règle de décision est satisfaite (c'est une ligne de référence, pas le test principal déclaré).
- **Les signaux du corps n'ajoutent rien.** Test principal : trois portes ensemble, **−0,0005 nat [−0,0011 ; +0,0001]** (développement : −0,0005 [−0,0014 ; +0,0001]). La règle n'est pas satisfaite, et l'écart est vingt fois sous le seuil de 0,01. Fréquence cardiaque seule, test : −0,0007 [−0,0019 ; −0,0000], exploratoire et non corrigé, non retenu.
- **Pistes testées en développement sans gain** (retirées avant le test) : voisins semblables (âge, sexe, ressemblance des réponses), vidéo précédente, état des notes de valence/arousal, température selon la fatigue.

**Lecture avec NOESIS-Trace.** Deux analyses indépendantes disent la même chose : le corps d'une personne seul reste faible (≈ 0,59 d'AUC pour NOESIS), et ses écarts à sa propre normale n'améliorent pas la prévision. Les signaux physiologiques renseignent sur **la vidéo** (la foule), pas sur **l'écart de la personne**. Les deux approches se complètent : NOESIS-Trace donne un prior de départ pour une vidéo sans notes, l'agent personnel adapte ce prior à la personne. Nous n'avons **pas** testé cette combinaison.

## Démonstration

[`demo.html`](demo.html) est une page autonome (en anglais, à ouvrir dans un navigateur). Elle montre le mélange d'émotions par thème de clip, une simulation du piège du démarrage à froid (la personne y est simulée, et la page le dit), l'échelle des composants, la courbe selon la longueur de l'historique, le test verrouillé et la comparaison personne / foule. Tous ses chiffres viennent des fichiers de `resultats/` ; elle ne contient aucune donnée individuelle (les mélanges par thème sont des moyennes sur au moins 170 essais).

## Limites

- **40 personnes en test** : 23 des 63 ont 20 essais utilisables ou moins et ne peuvent pas être notées après le 20ᵉ.
- Tout le gain personnel vient de l'**historique de notes** : on ne peut pas séparer « elle ressent autrement » de « elle déclare autrement ».
- L'agent suppose des notes antérieures de la personne et des notes d'autres spectateurs sur la vidéo. NOESIS-Trace, lui, démarre à froid.
- Les signaux du corps sont centrés **par personne sur toute la session** (sans aucune note, mais non causal : un système déployé aurait besoin d'une version glissante).
- L'accord de l'équipe, exigé par l'avenant v1.5 (point 6), n'a **pas** été obtenu avant l'ouverture du test (jour limite) ; l'avenant v1.6 le consigne, mais cite à tort la version v1.1. `PREREG.md` est laissé tel quel pour que son empreinte reste vérifiable. Un avenant v1.5 (porte « calme » respiration + variabilité cardiaque, EEG) est **abandonné** : le job gates seul n'existe plus depuis le nettoyage du 27 novembre.
- Aucune donnée des yeux n'est utilisée (avis des organisateurs).

## Reproduire

```bash
pip install -r requirements.txt
export HABS_DATA=<dossier du jeu de données Hugging Face>      # labels_train.csv, participants_train.csv
mkdir -p out && cp <sortie du job>/gates_all.csv.gz <sortie du job>/gsr_qc.csv out/
python 20_full_eval.py                      # développement, 5 plis, quelques minutes (CPU)
python figure.py                            # fig_test.png à partir de resultats/p20v2_test_results.json
```

Le test verrouillé est **déjà ouvert** (`OPEN_TEST=1 python 20_full_eval.py --frozen` refuse de tourner une seconde fois). Ses résultats complets sont dans `resultats/`.
