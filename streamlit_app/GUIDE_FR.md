# Présenter NeuroBreast AI

**Streamlit** transforme un programme Python en interface web locale. Le navigateur affiche les boutons, les graphiques Plotly et les tableaux. Quand on change une valeur, Streamlit relance le script. Le menu appelle la fonction de la page choisie. Le cache de données évite de relire les CSV et le cache de ressources garde le modèle en mémoire. Aucun apprentissage ne démarre pendant la visite.

## Parcours des neuf pages

1. **Home**. Chaque petit trait représente une observation évaluée hors apprentissage. Montrer une ligne sans erreur puis une ligne avec des erreurs. Une ligne correspond à un pli externe.
2. **Dataset Exploration**. Choisir Mean Radius puis comparer les boîtes par classe. Les deux distributions se chevauchent. Les 569 observations comprennent 357 cas bénins et 212 malins. Les identifiants sont exclus.
3. **ANN Architecture**. Passer de Adam à SCG puis au réseau optimisé. Les 30 entrées alimentent des neurones qui calculent une somme pondérée avec un biais. Une fonction d’activation introduit la non-linéarité. La sortie sigmoïde donne un score pour la classe 1. SCG utilise deux sorties softmax. La rétropropagation calcule les dérivées de la perte. L’optimiseur ajuste les poids. L’arrêt anticipé conserve les meilleurs poids selon la perte de validation.
4. **Taguchi Optimization**. Les quatre répartitions indiquent les parts d’apprentissage, de validation et de test. Le balayage complet croise 11 largeurs avec quatre répartitions. Dans le plan L9, chaque paire de niveaux apparaît une fois pour deux facteurs quelconques. On étudie largeur, activation, pénalité L2 et mise à l’échelle. Le rapport signal/bruit pénalise les faibles précisions de classification. On maximise sa moyenne par niveau puis on vérifie la combinaison. Cette confirmation réutilise les plis internes.
5. **Model Performance**. Commencer par Smoothed stack (98,77 %), puis choisir Tuned ANN dans les r?sultats initiaux. Lire la matrice par ligne réelle et colonne prédite. Un faux négatif est une observation maligne classée bénigne. La sensibilité est la fraction de cas malins détectés, la spécificité la fraction de cas bénins reconnus. La moyenne donne le même poids à chaque pli. Le calcul groupé rassemble toutes les prédictions. Les tailles de plis diffèrent légèrement.
6. **Prediction Center**. Choisir Random, puis Predict, puis Reveal Actual Diagnosis. Refaire avec Misclassified. La démo relit une décision historique hors pli. Les valeurs saisies et les fichiers CSV passent par un autre modèle final. Les scores ne sont pas des estimations de risque médical.
7. **Explainable AI**. L’importance globale mesure la baisse moyenne d’exactitude après permutation d’une variable. Pour une ligne, on remplace chaque valeur à tour de rôle par la médiane de développement. Une barre positive indique que la valeur initiale augmente le score malin par rapport à ce remplacement. Les corrélations compliquent cette lecture. Aucun effet causal ne peut être déduit.
8. **Research Comparison**. Distinguer les trente simulations et la validation croisée. Les résultats publiés viennent des lignes Average des tables 3 et 7. Les résultats locaux viennent de comparison.csv, scores.csv, runs.csv et predictions.csv. Le gain estimé sur Adam est de 0,71 point. L’intervalle approximatif inclut zéro.
9. **About the Project**. Montrer les références, les limites et le rapport PDF. Remplir team.json avant la séance. Les changements dans le formulaire restent temporaires sauf si on enregistre le fichier téléchargé.

## Questions techniques

**Pourquoi trente variables ?** On décrit dix propriétés des noyaux, chacune par sa moyenne, son erreur standard et la moyenne de ses trois plus grandes valeurs. Le modèle attend exactement cet ordre. Le code vérifie les colonnes et refuse les valeurs manquantes ou infinies.

**Comment Python obtient-il une prédiction ?** La fonction model charge avec joblib un fichier local de confiance. Pour la saisie, le pipeline final centre chaque variable sur la médiane et la divise par son écart interquartile appris. Le réseau utilise 20 neurones logistiques et L-BFGS avec une pénalité L2 de 1. predict fournit la classe et predict_proba le score. Les valeurs hors plage déclenchent un avertissement sans être corrigées.

**Pourquoi plusieurs chiffres ?** 97,72 % pour l'ANN optimisé, 98,24 % pour le stacking initial et 98,77 % pour le nouveau smoothed stack. Ce dernier moyenne les trois meilleurs réglages de chaque famille avant la régression logistique finale. Le modèle ANN réentraîné pour la démo ne possède pas de mesure indépendante.

**Pourquoi la comparaison reste-t-elle exploratoire ?** Les partitions exactes de l'article restent inconnues. Le nouveau score est supérieur numériquement à 98,70 %, mais il ne prouve pas une supériorité statistique.

**L’optimisation est-elle rentable ?** Le réseau régularisé fixe et le réseau optimisé font chacun treize erreurs. La recherche coûte beaucoup plus de temps. Pour conclure sur la généralisation, il faudrait une cohorte externe indépendante.

**Comment présenter le nouveau résultat ?** 98,77 % dépasse numériquement les 98,70 % de la Table 7. On passe de 10 à 7 erreurs sur les mêmes plis ; les partitions de l'article restent inconnues. La démo de prédiction reste un ANN distinct.
