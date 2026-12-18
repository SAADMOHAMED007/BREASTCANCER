# Soutenance · 36 questions et réponses

### Données

1. **Quel est le problème étudié ?** Prédire l’étiquette bénigne ou maligne à partir de mesures de noyaux cellulaires et vérifier si le réglage de l’ANN améliore la généralisation.
2. **Que représente une ligne ?** Un enregistrement issu d’une image de prélèvement par aiguille fine. Ce fichier contient des mesures numériques.
3. **Pourquoi 30 variables ?** Dix caractéristiques sont résumées par la moyenne, l’erreur standard et la moyenne des trois valeurs les plus grandes.
4. **Pourquoi retirer l’identifiant ?** Il sert à reconnaître un dossier. Il pourrait introduire des associations accidentelles avec l’ordre de collecte.
5. **Pourquoi choisir M comme classe positive ?** Pour que le rappel mesure directement la proportion de cas malins retrouvés. On compte 212 M et 357 B.
6. **Que prédit le modèle naïf ?** Toujours B. Il atteint environ 62,74 % d’exactitude et manque les 212 cas malins.
7. **Pourquoi conserver les valeurs extrêmes ?** Une observation éloignée peut contenir de l’information. Les 14 valeurs signalées pour le rayon moyen ne prouvent pas une erreur.

### Reproduction

8. **Qu’avez-vous gardé du premier carnet ?** L’encodage, la normalisation locale, la boucle Adam, les graines, les plis et les 19 modèles classiques.
9. **Les résultats initiaux sont-ils vérifiés ?** Oui. Adam donne 98,08 % en apprentissage, 97,25 % en validation, 96,24 % en test avec un écart-type de 2,30 points et 97,01 % en validation croisée. Six tirages atteignent 98,8 %. Le SVM quadratique retrouve 98,06 %.
10. **Pourquoi deux sorties ?** Le softmax transforme deux scores en probabilités de somme un. La probabilité maligne correspond à la sigmoïde de leur différence.
11. **Pourquoi l’entropie croisée ?** Elle pénalise fortement une probabilité très faible attribuée à la vraie classe. Elle permet le calcul d’un gradient.
12. **Quelle différence entre SCG et Adam ?** SCG estime une courbure le long d’une direction. Adam adapte les pas par paramètre à partir des gradients récents. Le supplément indique trainscg.
13. **Pourquoi arrêter tôt ?** La perte de validation peut remonter alors que celle du train baisse. On restaure les poids du minimum. La figure 5 indique 20 et l’arrêt est à 26.
14. **Pourquoi deux découpages ?** Le script utilise 70/15/15, mais le texte parle aussi de 399 dossiers puis de 170 autres. On obtient 96,86 % et 97,20 % avec SCG. On garde les deux résultats.

### Expériences

15. **Pourquoi le L21 pose-t-il problème ?** Une paire de facteurs binaires donne quatre couples. Il faudrait 21/4 observations par couple, ce qui est impossible.
16. **Comment vérifier L9 ?** Pour chaque paire de colonnes, compter les neuf couples de niveaux. Chacun apparaît exactement une fois.
17. **Le balayage est-il le L9 ?** Non. Le balayage croise 11 largeurs et quatre découpages avec dix répétitions. Le L9 comporte quatre facteurs à trois niveaux.
18. **Que signifie le rapport signal sur bruit ?** On prend la moyenne des inverses des carrés des exactitudes, puis −10 fois son logarithme décimal. Une mauvaise répétition pèse davantage.
19. **Quel facteur domine ?** Dans ce plan, la pénalité L2 a la plus forte amplitude moyenne, environ 0,105 dB. Le niveau 1 est choisi dans les dix plis.
20. **Quinze neurones sont-ils optimaux ?** On ne peut pas l’affirmer. L9 retient 15 dans quatre plis, 20 dans cinq et 10 dans un.
21. **Quel intérêt a TPE ?** Il utilise les résultats précédents pour proposer les réglages suivants. Douze essais par pli limitent le coût et ne garantissent aucun optimum global.

### Classifieurs

22. **Pourquoi standardiser ?** Une variable exprimée avec de grands nombres peut dominer une distance. Les moyennes et écarts-types sont estimés dans le train.
23. **Que fait le noyau quadratique ?** Il permet une frontière courbe avec des interactions de degré deux. Ici le SVM donne dix faux négatifs et un faux positif.
24. **Pourquoi tester PCA ?** Pour résumer des mesures corrélées. Les axes de variance maximale peuvent perdre une information utile à la classe.
25. **Quel filtre s’en sort bien ?** ANOVA suivi de la régression logistique atteint 98,07 %, contre 97,72 % environ pour la régression simple. La différence observée reste fragile.
26. **Comment éviter une fuite dans RFE ?** Recommencer les éliminations dans chaque sous-ensemble d’apprentissage. Sinon les étiquettes des cas évalués peuvent influencer les colonnes.
27. **Comment distinguer les votes ?** Le vote dur compte les classes. Le vote doux moyenne les probabilités. Les poids sont choisis en validation interne. Les deux variantes probabilistes atteignent 97,89 %.
28. **Comment fonctionne le stack ?** Un modèle logistique combine les probabilités hors pli de quatre modèles. Ces quatre modèles sont ensuite réajustés sur tout le train externe avant le test.

### Évaluation

29. **Pourquoi deux boucles de validation ?** Les cinq plis internes servent au choix. Les dix plis externes servent à mesurer le résultat de ce choix.
30. **Quel est le meilleur score observé ?** Le stack atteint 98,24 %, avec 353 vrais négatifs, 206 vrais positifs, quatre faux positifs et six faux négatifs.
31. **Pourquoi le rappel affiché diffère-t-il de 206/212 ?** La table moyenne les rappels des plis sans les pondérer. Le calcul global pondère par les effectifs malins.
32. **L’ANN réglé apporte-t-il un gain certain ?** Le gain moyen est de 0,71 point sur Adam. L’intervalle approximatif va de −1,07 à +2,48 points. Il contient zéro.
33. **Pourquoi éviter un test t ordinaire ?** Les trains se recouvrent. On augmente l’erreur standard avec un terme lié au rapport test sur développement. Cette correction reste approximative.
34. **Comment interpréter la texture maximale ?** Quand on mélange worst_texture, le score du stack baisse en moyenne de 2,46 points. Il s’agit de la moyenne des trois plus grandes textures. Cette association ne prouve aucune cause.
35. **Une AUC élevée suffit-elle ?** Non. Elle indique un bon classement sur plusieurs seuils. Au seuil retenu, le stack et le réseau réglé manquent six mêmes cas malins.
36. **Avez-vous dépassé l’article ?** Aucun objectif moyen n’a été atteint. On a montré qu’un réseau simple et régularisé fait autant d’erreurs que la recherche coûteuse. Une cohorte différente reste nécessaire pour juger le transfert.
