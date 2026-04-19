# Script oral – Partie MLP (~10 minutes)
### Réidentification des jaguars – Groupe N°33

---

## Slide 23 – Transition vers la partie MLP
*(~30 secondes)*

> "On va maintenant passer à la deuxième partie du projet, qui porte sur l'approche MLP. Là où mon collègue a travaillé sur les réseaux convolutionnels, moi je me suis concentré sur un classifieur dense entraîné directement sur les pixels aplatis. L'objectif : évaluer jusqu'où on peut aller avec une architecture plus simple, et identifier les leviers qui font vraiment la différence."

---

## Slide 24 – Approche & méthodologie
*(~1 minute 30)*

> "Avant de rentrer dans les expériences, je veux clarifier comment on évalue les modèles.

> On n'a pas utilisé l'accuracy comme métrique principale. Pourquoi ? Parce que l'accuracy mesure si le modèle classe bien une image parmi 31 identités, mais ça ne nous dit pas s'il est capable de retrouver un jaguar spécifique dans une galerie d'images. Ce qu'on cherche vraiment, c'est la ré-identification.

> On a donc utilisé l'**IB-mAP** — l'Identity-Balanced Mean Average Precision — qui évalue la qualité du ranking : pour chaque image requête, on trie la galerie par similarité cosinus et on mesure si les bonnes images arrivent en haut. La particularité de l'IB-mAP, c'est qu'elle équilibre les résultats par identité, ce qui évite que les jaguars les plus représentés dans le dataset dominent le score.

> On regarde aussi le Rank@1, qui répond à une question simple : la première image retournée est-elle du bon jaguar ?

> Pour chaque expérience, on a lancé **5 seeds différentes** — 42, 123, 456, 789, 1337 — ce qui nous permet de mesurer la variance et de savoir si un résultat est reproductible ou si c'est juste de la chance.

> Passons maintenant aux expériences, en partant du baseline."

---

## Slide 25 – Baseline E00
*(~1 minute 30)*

> "L'expérience E00 est notre point de référence. Architecture minimaliste : une seule couche cachée de 512 neurones ReLU, un embedding de 64 dimensions, optimiseur Adam avec learning rate 1e-3, batch size 64, early stopping avec patience 15.

> Résultat : **IB-mAP = 0.393 ± 0.023**, Rank@1 = 0.592. Ce qui veut dire que sur la première image retournée, on tombe sur le bon jaguar 59% du temps.

> Ce qui est encourageant ici, c'est la variance faible entre seeds : 0.023, ce qui indique que l'entraînement est stable et reproductible. Les courbes montrent une convergence propre sans comportements erratiques.

> Ce score de 0.393 va servir de référence pour toute la suite. L'objectif de chaque expérience est de dépasser ce chiffre de façon significative."

---

## Slide 26 – E01–E04 : Activations & optimiseurs
*(~2 minutes)*

> "On a ensuite exploré deux axes : les fonctions d'activation et les optimiseurs.

> **E01** : on remplace ReLU par Tanh. Résultat catastrophique : IB-mAP chute à **0.182**, soit une perte de 0.211 par rapport au baseline. Tanh sature pour les valeurs éloignées de zéro, ce qui bloque les gradients et empêche l'apprentissage. Conclusion directe : ReLU reste notre activation de référence.

> **E02** : on teste Adam avec un learning rate 10 fois plus élevé, à 1e-2. IB-mAP = **0.200**. Le modèle oscille, ne converge pas, l'early stopping s'active très tôt. Trop agressif.

> **E03** : à l'inverse, lr=1e-4, 10 fois plus faible. On obtient **0.345**, plus stable que E02 mais en dessous du baseline. Le modèle converge bien mais trop lentement pour atteindre son optimum dans les 100 epochs. lr=1e-3 reste le meilleur équilibre.

> **E04** : on teste SGD avec momentum=0.9 et lr=1e-2, le même réglage qui fonctionnait très bien pour les CNN de mon collègue. Sur le MLP, c'est nettement inférieur : **0.238**, avec une variance élevée — le rank@1 a un écart-type de 0.097. SGD ne s'adapte pas de la même façon sur les couches denses. Adam reste clairement l'optimiseur de référence pour cette architecture.

> La conclusion de ce bloc : les hyperparamètres de base sont bien fixés avec ReLU + Adam lr=1e-3. On va maintenant explorer l'architecture elle-même."

---

## Slide 27 – E05 : Dimension d'embedding
*(~1 minute)*

> "L'intuition derrière E05 : l'embedding est le cœur de la ré-identification. C'est dans cet espace que les similarités cosinus sont calculées. Si on double la dimension de 64 à 128, est-ce qu'on encode des motifs plus fins ?

> Résultat : **0.338 ± 0.079**. Non seulement c'est inférieur au baseline, mais la variance est la plus élevée de toutes nos expériences. Certaines seeds arrivent à de bons scores, d'autres échouent complètement. Ça signifie que l'architecture actuelle — une seule couche cachée — n'a pas la capacité nécessaire pour bien exploiter 128 dimensions d'embedding. Le modèle est trop simple pour tirer profit d'un espace plus grand.

> Conclusion : augmenter la dimension d'embedding nécessite d'augmenter aussi la profondeur du réseau."

---

## Slide 28 – E06–E07 : Profondeur
*(~1 minute)*

> "On passe à l'exploration de la profondeur.

> **E06** : deux couches cachées, 512 puis 256 neurones ReLU, embedding 64. IB-mAP = **0.377 ± 0.017**. Légèrement inférieur au baseline, mais variance plus faible — le modèle est plus stable. La profondeur seule, sans augmenter l'embedding, ne suffit pas à progresser.

> **E07** : on combine les deux — architecture [512, 256] avec embedding 128. On s'attendait à ce que la combinaison lève les limitations observées séparément. Résultat : **0.364 ± 0.014**. Toujours en dessous du baseline. La profondeur et la grande dimension ensemble rendent l'optimisation plus difficile, sans mécanisme de stabilisation.

> Ce que nous dit E07, c'est que le problème n'est pas la capacité architecturale — c'est la **stabilité de l'apprentissage**. Et ça nous amène directement à la dernière expérience."

---

## Slide 29 – E08–E09 : Dropout vs Batch Normalization
*(~1 minute 30)*

> "Pour stabiliser l'apprentissage dans l'architecture [512, 256] + emb=128, on a testé deux stratégies de régularisation.

> **E08** : Dropout de 0.3 après chaque couche. L'idée : si le modèle sur-apprend, masquer aléatoirement 30% des neurones devrait forcer des représentations plus robustes. Résultat : **0.262 ± 0.021**. Pire que tout. Le dropout est trop agressif ici — il ne laisse pas au modèle assez de signal pour apprendre des embeddings discriminants. Le problème n'était pas le sur-apprentissage.

> **E09** : Batch Normalization avant chaque activation ReLU. La BN normalise les activations par mini-batch, ce qui stabilise les distributions entre les couches et facilite la propagation du gradient. Résultat : **IB-mAP = 0.498 ± 0.030**, Rank@1 = **0.683**.

> C'est le meilleur résultat de toutes nos expériences MLP. +0.105 par rapport au baseline E00, et la variance reste raisonnable à 0.030. Les 5 seeds convergent toutes de façon cohérente — ce n'est pas un artefact de seed. La BN est le vrai levier manquant : elle permet à l'architecture plus profonde avec grand embedding de pleinement fonctionner."

---

## Slide 30 – Conclusion MLP
*(~1 minute)*

> "Pour résumer ce qu'on a appris dans cette partie MLP.

> Le baseline Adam + ReLU + emb=64 est déjà un point de départ solide à 0.393. Tanh et SGD sont clairement inadaptés à cette architecture. Augmenter seul la dimension de l'embedding ou la profondeur ne suffit pas — il faut les deux en même temps, et surtout, il faut stabiliser l'apprentissage avec de la Batch Normalization.

> Le meilleur modèle MLP atteint 0.498 d'IB-mAP, ce qui est un résultat encourageant pour une architecture aussi simple. Mais les MLP ont une limite fondamentale : ils travaillent sur des pixels aplatis, sans aucune notion de structure spatiale. Ils ignorent les textures locales, les patterns de rosettes — exactement ce que les CNN de mon collègue exploitent par nature.

> La comparaison directe avec les résultats CNN permettra de quantifier cet écart."

---

*Durée totale estimée : ~10 minutes*
*Rappel : mettre les courbes IB-mAP sur chaque slide d'expérience pour illustrer les convergences en direct*
