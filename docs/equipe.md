# Guide de travail pour cinq étudiants

Proposition de répartition à valider en équipe. Cette liste ne certifie aucune contribution passée. Chaque personne doit refaire un contrôle, expliquer une figure, rédiger sa partie et relire celle d’un autre membre. Consigner le travail réellement effectué avec date et fichier.

## 1 · Qualité et exploration

Responsable proposé du carnet 01, de data/wdbc.names, du début de src/core.py et de eda dans outputs.py. Vérifier la première observation et les champs 3, 13 et 23. Refaire le comptage 357 B et 212 M. Expliquer les histogrammes normalisés, la corrélation et les valeurs extrêmes. Écrire la section 5, puis vérifier les entrées de la section 7. Préparer les questions 1 à 7.

## 2 · Réseau et reproduction

Carnet 02, objective, scg, train_ann et replay.py. Tracer à la main le chemin d’une ligne vers les deux probabilités. Vérifier la graine 100 et expliquer la différence entre un minimum de validation et la dernière époque. Comparer les moyennes SCG et Adam ainsi que les tailles des deux découpages. Documenter les sections 6 et 7, relire la méthode de validation. Questions 8 à 14.

## 3 · Plans et optimisation

Carnets 03 et 06, design.py et première partie de nested.py. Compter les paires de niveaux dans deux colonnes de L9, puis retrouver le meilleur niveau de pénalité d’un pli à partir des scores internes. Vérifier choice.json et différencier l’essai de confirmation de l’évaluation externe. Rédiger la section 8 et les ablations de la section 11. Relire la comparaison Adam. Questions 15 à 21.

## 4 · Modèles, variables et ensembles

Carnets 04 et 05, legacy.py, selectors et fin de nested.py. Expliquer les 19 modèles repris et le RUSBoost ajouté. Comparer régression simple, ANOVA, SVM quadratique, vote et empilement. Reconstituer le trajet d’une observation dans le méta-modèle. Décrire les modèles de la section 9 et la comparaison des ensembles. Vérifier les explications de variables. Questions 22 à 28.

## 5 · Évaluation et intégration

Carnet 07, main.ipynb, outputs.py, explain.py et tests/check.py. Recalculer les métriques et la différence appariée. Vérifier les erreurs communes, les limites et les liens du rapport. Coordonner les sections 10, 12 à 14. Contrôler le README sur une copie. Questions 29 à 36.

## Fiche de lecture du code

| Étape | Entrée et opération | Sortie à interpréter et piège |
|---|---|---|
| core.py | Le fichier sans en-tête devient une matrice de 569 lignes et 30 colonnes. B vaut zéro et M vaut un. | Une inversion des étiquettes échange sensibilité et spécificité. |
| split_3way | Une graine fixe les indices. Les proportions viennent de l’article. On retire le test puis on recalcule la proportion de validation. | Trois groupes sans intersection dans un tirage. Leurs tailles sont arrondies. |
| train_ann | Les bornes du train transforment les autres groupes. Adam ajuste les poids par lots de 32 comme dans le carnet initial. | Une copie conserve le réseau de perte minimale. Une simple référence changerait à chaque époque. |
| objective et scg | Le réseau compare les probabilités aux classes. Le gradient donne une direction locale. SCG estime la courbure pour régler le pas. | La perte doit être contrôlée sur validation. Refuser un pas conserve les poids. Les six échecs sont déduits des figures de l’article. |
| one_run et one_fold | La première fonction utilise un tirage. La seconde fournit les indices du pli. | Les statistiques de train excluent la validation. Les tests du balayage restent masqués. |
| design.py | Sur les scores internes en pourcentages, la moyenne des inverses des carrés donne plus de poids aux mauvais résultats. | Un grand S/B est préférable. Un rang élevé dans L9 ne mesure pas une causalité. |
| ann et Stopped | On modifie un seul élément de la référence pour les ablations. Le réseau Adam garde 15 % pour son arrêt avant la normalisation. | Deux couches ajoutent des paramètres. Une convergence incomplète peut fausser la comparaison. |
| validate et search | Les cinq plis internes comparent les candidats. Grille pour peu de valeurs, tirage aléatoire pour les arbres et SVM, TPE pour les réseaux. | Le meilleur score interne est optimiste. Seul le pli externe évalue la procédure choisie. |
| selectors | On conserve 10 ou 20 dimensions pour tester deux réductions simples sur 30. Le filtre corrélation privilégie les variables liées à la classe et peu redondantes. | ANOVA compare les moyennes. MI détecte aussi des liens non linéaires. RFE élimine par étapes. L1 classe par coefficients absolus. PCA résume la variance sans cible. |
| Ensembles | Les votes combinent des décisions ou des probabilités. Le SVM est calibré sur trois sous-plis. La régression finale apprend à combiner les prédictions hors pli. | Des erreurs identiques limitent le bénéfice. Une prédiction faite sur son propre exemple d’entraînement favoriserait le surapprentissage. |
| metrics et interval | Les étiquettes réelles, scores et décisions donnent les quatre cases de la matrice. Les écarts sont calculés pli par pli. | L’intervalle tient compte approximativement du chevauchement. Les plis restent dépendants. |
| explain et outputs | On mélange une colonne huit fois dans chaque test après entraînement. CatBoost fournit aussi les valeurs SHAP sur le score brut. | Une baisse indique une dépendance du modèle. Les variables corrélées peuvent se remplacer. Aucun retour vers le réglage. |

## Répétition commune

Chaque membre doit expliquer les deux protocoles, justifier le choix de M, localiser une source de fuite, lire la matrice du stack et discuter l’intervalle de l’ANN. Faire ensuite tourner les rôles. Préparer ensemble le résumé, l’introduction, la revue des travaux et la bibliographie. Conserver un journal des vérifications, des problèmes rencontrés et des décisions.

## Extension finale (carnets 08 et 09)

Responsables 4 et 5 : expliquer les 29 familles et le top-trois, vérifier les prédictions avec tests/check_extensions.py et interpréter les résultats du smoothed stacking : 98,77 %, 562/569 et 7 erreurs. Questions 37 à 44. Le rapport source inclut l'extension ; le PDF comprend une synthèse actualisée avant le rapport historique.
