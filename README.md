# Échecs : le temps de réflexion comme un processus de diffusion

[![tests](https://github.com/hamelayen-create/echecs-diffusion-decision/actions/workflows/tests.yml/badge.svg)](https://github.com/hamelayen-create/echecs-diffusion-decision/actions/workflows/tests.yml)

Combien de temps un joueur réfléchit-il avant de jouer, et pourquoi se trompe-t-il ? Ce dépôt applique à **515 000 coups réels de Lichess** le **modèle de diffusion** de Ratcliff, le modèle de référence de la décision en neurosciences cognitives. Ce modèle décrit aussi bien le temps de réponse d'un singe que l'activité de ses neurones du cortex pariétal (Gold et Shadlen, 2007).

L'idée tient en une phrase : pendant la réflexion, le joueur accumule des indices bruités en faveur du bon coup. Il joue quand le cumul atteint une borne. Si le bruit l'emporte et que le cumul atteint l'autre borne, il commet une erreur.

![Modèle](figures/01_modele.png)

## Ce que dit le modèle

| Paramètre | Sens | Effet attendu |
|---|---|---|
| **v** (dérive) | qualité de l'information extraite par seconde | plus v est grand, plus on est rapide **et** juste |
| **a** (écart entre les bornes) | prudence, quantité d'indices exigée | plus a est grand, plus on est lent **mais** juste |
| **t0** | temps non décisionnel (geste, lecture) | décale tous les temps |
| **sv** | variabilité de v d'une position à l'autre | rend les **erreurs plus lentes** que les bons coups |

Le niveau et la cadence n'agissent pas sur les mêmes paramètres. C'est ce que montrent les données.

## Résultats

### 1. Les données

Les données proviennent de la base ouverte de Lichess (licence CC0), parties classées de novembre 2026. On en a téléchargé les 60 premiers Mo, puis gardé les 18 992 parties qui ont à la fois l'évaluation du moteur et la pendule. Pour chaque coup :

- le **temps de réflexion** est l'écart entre deux lectures de pendule, à la seconde près ;
- c'est une **erreur** si le coup fait perdre au moins 10 points de probabilité de gain (seuil « mistake » de Lichess), calculés à partir de l'évaluation avant et après le coup ;
- on écarte les 8 premiers coups de chaque camp (théorie d'ouverture) et les positions déjà décidées (|éval| ≥ 5 pions).

Sur les parties de 10 minutes (111 537 coups), 20,7 % des coups sont des erreurs. **Les erreurs prennent en moyenne 13,6 s, contre 9,9 s pour les bons coups.** C'est la signature attendue d'un modèle de diffusion avec sv > 0 : les positions difficiles (v faible) produisent à la fois des réflexions longues et des erreurs.

### 2. Le niveau agit sur la dérive, pas sur la prudence

Parties de 10 minutes, par tranche d'Elo :

| Elo | coups | erreurs | temps moyen | dérive v | borne a |
|---|---|---|---|---|---|
| < 1200 | 18 941 | 31,5 % | 11,2 s | 0,11 ± 0,01 | 6,14 ± 0,04 |
| 1200–1500 | 26 643 | 23,1 % | 10,5 s | 0,24 ± 0,02 | 6,26 ± 0,10 |
| 1500–1800 | 31 147 | 19,4 % | 10,4 s | 0,27 ± 0,02 | 6,31 ± 0,07 |
| 1800–2100 | 24 387 | 15,6 % | 10,9 s | 0,36 ± 0,02 | 6,50 ± 0,11 |
| ≥ 2100 | 10 419 | 10,9 % | 10,8 s | 0,32 ± 0,02 | 5,75 ± 0,07 |

(± : intervalle à 95 %.) Le taux d'erreur est divisé par trois, alors que **le temps par coup ne change pas**. Le modèle l'explique ainsi : la dérive triple entre moins de 1 200 et 1 800–2 100 Elo, tandis que la borne reste stable autour de 6. Un joueur fort n'est pas plus prudent : il extrait plus d'information de chaque seconde de réflexion.

### 3. La cadence agit sur la borne : le compromis vitesse-précision

Même tranche de joueurs (1 500–1 800 Elo), quatre cadences :

| Cadence | coups | temps moyen | erreurs | borne a |
|---|---|---|---|---|
| 1 min | 16 943 | 1,8 s | 22,9 % | 2,99 ± 0,05 |
| 3 min | 21 191 | 4,1 s | 20,1 % | 5,01 ± 0,11 |
| 5 min | 13 080 | 6,5 s | 19,3 % | 5,78 ± 0,17 |
| 10 min | 31 147 | 10,4 s | 19,4 % | 6,31 ± 0,07 |

Avec plus de temps, les joueurs **relèvent leur seuil de décision** : la borne double entre 1 et 10 minutes. Le temps par coup est multiplié par 6, mais l'erreur ne baisse que de 23 % à 19 %.

![Niveau et cadence](figures/04_niveau_et_cadence.png)

### 4. Ce que le modèle reproduit, et ce qu'il manque

![Ajustement](figures/03_ajustement.png)

- **Reproduit** : la forme générale des temps (montée rapide, longue queue), la proportion d'erreurs (77 % de bons coups prédits contre 79 % observés), et le fait que les erreurs soient plus lentes, à tous les quantiles.
- **Manqué, côté rapide** : un pic de coups joués en 0 ou 1 s (pré-coups, reprises forcées, coups préparés pendant le temps de l'adversaire). Ce ne sont pas des décisions prises sur le coup, et le modèle ne peut pas les produire.
- **Manqué, côté lent** : les longues réflexions. Le 90ᵉ centile observé est de 23 s pour les bons coups et 31 s pour les erreurs, contre 16 et 18 s pour le modèle. Une position critique déclenche un calcul qui dure bien plus longtemps qu'une simple accumulation d'indices.
- **Zeitnot** : par tranche de temps restant à la pendule, les estimations sont instables (a passe de 6,3 à 8,1 puis à 4,5) et ne racontent pas d'histoire nette. Elles sont dans `results.json` mais ne sont pas interprétées : en zeitnot, les positions elles-mêmes changent (finales simplifiées, coups forcés).

### 5. L'estimateur est validé, et l'arrondi à la seconde compte

40 jeux de 20 000 coups ont été simulés avec les paramètres de la tranche 1 500–1 800, puis lus à la seconde comme sur Lichess.

| | vrai | arrondi modélisé | arrondi ignoré |
|---|---|---|---|
| v | 0,27 | 0,270 (é.-t. 0,004) | 0,263 |
| a | 6,3 | 6,33 (0,03) | 6,44 |
| t0 | 0,30 | 0,30 (0,02) | **0,08** |
| sv | 0,20 | 0,197 (0,009) | 0,185 |

Ignorer que la pendule est lue à la seconde fait croire à un temps non décisionnel presque nul.

![Validation](figures/02_validation.png)

## Méthode

- **Densité du premier passage.** Pour un mouvement brownien avec dérive entre deux barrières, on calcule la densité par deux séries : une « temps courts » (méthode des images) et une « temps longs » (développement de Fourier), en choisissant la plus rapide (Navarro et Fuss, 2009). Le calcul se fait en logarithme pour rester stable. La variabilité de dérive sv s'intègre exactement (v gaussien), ce qui donne une formule fermée.
- **Arrondi de la pendule.** Si chaque lecture est tronquée à la seconde, l'écart observé vaut le vrai temps plus une erreur de loi **triangulaire** sur ]−1, 1[. La vraisemblance d'un coup est donc la densité convoluée avec ce triangle, calculée par quadrature de Gauss-Legendre (16 nœuds par demi-intervalle). Comme les temps sont entiers, on regroupe les couples (temps, issue) identiques : 100 000 coups se réduisent à quelques centaines de termes, et un ajustement prend quelques secondes.
- **Contamination.** Une part ε des coups ne suit pas le modèle (distraction, pré-coup). On la modélise par un mélange avec une loi uniforme, ε étant **estimé** (Ratcliff et Tuerlinckx, 2002). Le fixer à 2 % biaisait a et sv sur données simulées sans contamination.
- **Estimation.** Maximum de vraisemblance sur (v, log a, log t0, log sv, logit ε) par L-BFGS-B, avec six points de départ. Les écarts-types viennent de la hessienne numérique, ramenés aux paramètres naturels par la méthode delta.
- **Tests** (10) : densité d'intégrale 1, probabilité de choix exacte, raccord des deux séries, formule de sv contre intégration numérique, symétrie des bornes, erreurs plus lentes quand sv > 0, vraisemblance arrondie de somme 1, simulation contre densité, estimation sur données simulées.

## Limites

- **Le joueur fort affronte des positions plus dures**, parce que son adversaire est fort aussi. La dérive mesure la qualité de l'information *relativement aux positions rencontrées*. Le léger recul de v au-delà de 2 100 Elo, accompagné d'une contamination plus forte (ε ≈ 9 %), en est peut-être un effet.
- **Les unités sont relatives.** Le bruit de diffusion est fixé à 1 par seconde, donc v et a sont mesurés *en unités de bruit*. Comparer a entre cadences suppose que ce bruit ne change pas d'une cadence à l'autre. Cette hypothèse est classique, mais invérifiable ici.
- **Un coup n'est pas un choix binaire.** On résume des dizaines de coups légaux en « bon coup / erreur ». Un modèle de course entre plusieurs accumulateurs serait plus fidèle.
- **La définition d'une erreur dépend du moteur** de Lichess et de sa profondeur d'analyse.

## Reproduire

```bash
pip install -r requirements.txt
python -m pytest -q                 # 10 tests, ~10 s
python run_all.py                   # figures/ et results.json, ~6 min
python scripts/extraire_lichess.py  # facultatif : refait data/ (Python ≥ 3.14, 60 Mo téléchargés)
```

```
ddm/model.py          densité du premier passage, variabilité de dérive, simulation, vraisemblance arrondie
ddm/estimation.py     maximum de vraisemblance, contamination, écarts-types
ddm/data.py           lecture des coups, probabilité de gain, définition d'une erreur
run_all.py            toutes les analyses et figures
scripts/              extraction depuis la base Lichess
```

## À maîtriser : questions d'entretien

1. **Pourquoi les erreurs sont-elles plus lentes avec sv > 0 ?** Les erreurs viennent surtout des essais où v est faible. Or un v faible donne aussi des temps longs. En moyennant sur v, les erreurs héritent des temps longs.
2. **Pourquoi deux séries pour une seule densité ?** La méthode des images (somme de gaussiennes réfléchies) converge vite quand t est petit. La série de Fourier (modes propres de l'équation de la chaleur entre deux murs) converge vite quand t est grand. Elles sont égales partout : un test le vérifie au point de raccord.
3. **D'où vient la loi triangulaire ?** Deux lectures tronquées à la seconde ont chacune une erreur uniforme sur [0, 1[. Leur différence suit la convolution de deux uniformes, c'est-à-dire un triangle sur ]−1, 1[.
4. **Le lien avec la finance ?** C'est le même objet qu'une option barrière : la densité du premier passage d'un brownien avec dérive donne le prix d'un call down-and-out (voir le projet [options exotiques](https://github.com/hamelayen-create/options-exotiques-monte-carlo)). Le modèle de diffusion est aussi un test séquentiel de Wald (SPRT) : parmi les règles qui atteignent un taux d'erreur donné, c'est celle qui minimise le temps moyen de décision (Bogacz et coll., 2006).
5. **Le lien avec le cerveau ?** Chez le singe, des neurones du cortex pariétal (aire LIP) ont une activité qui monte comme un cumul d'indices, jusqu'à un seuil qui déclenche le mouvement des yeux (Gold et Shadlen, 2007). Les interfaces cerveau-machine décodent ce type de signal.
6. **Pourquoi estimer ε plutôt que l'ignorer ?** Sans contamination, un seul coup aberrant (une réflexion de 300 s) peut avoir une vraisemblance quasi nulle et tirer toute l'estimation. Avec ε fixé à tort, on biaise a et sv. Estimer ε résout les deux problèmes.
7. **Qu'est-ce qui est identifiable ?** Multiplier v, a et le bruit par le même facteur laisse les prédictions inchangées. On fixe donc le bruit à 1. C'est un choix d'unité, pas une hypothèse.

## Références

- Wald, A. (1947). *Sequential Analysis*. Wiley.
- Ratcliff, R. (1978). A theory of memory retrieval. *Psychological Review*.
- Ratcliff, R., Tuerlinckx, F. (2002). Estimating parameters of the diffusion model: approaches to dealing with contaminant reaction times and parameter variability. *Psychonomic Bulletin & Review*.
- Bogacz, R., Brown, E., Moehlis, J., Holmes, P., Cohen, J. D. (2006). The physics of optimal decision making. *Psychological Review*.
- Gold, J. I., Shadlen, M. N. (2007). The neural basis of decision making. *Annual Review of Neuroscience*.
- Ratcliff, R., McKoon, G. (2008). The diffusion decision model: theory and data for two-choice decision tasks. *Neural Computation*.
- Navarro, D. J., Fuss, I. G. (2009). Fast and accurate calculations for first-passage times in Wiener diffusion models. *Journal of Mathematical Psychology*.

## Licence

Code sous licence MIT. Données : [base ouverte de Lichess](https://database.lichess.org), CC0.
