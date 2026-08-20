# Article 2 — AMR in a hospital transfer network (target: *BIOMATH*)

**Antibiotic Stewardship and Infection Control in a Hospital Transfer Network:
Threshold Analysis and Optimal Allocation** — Y. Youssouf Yaya.

## Contenu du dossier

| Fichier | Rôle |
|---|---|
| `manuscript.tex` | Manuscrit (anglais), **au gabarit BIOMATH** (IEEEtran, 11 pt, deux colonnes), **14 pages**. `latexmk -pdf` ; biblatex + biber, style `ieee`. |
| `supplementary.tex` | **Matériel supplémentaire** : preuves de routine, modèle à un service, validation, schéma stochastique, sensibilité et robustesse, centralité, positionnement bibliographique, notation, paramètres et figures complémentaires. Lié au manuscrit par `xr-hyper` dans les deux sens. |
| `IEEEtran.cls` | Classe imposée par la revue, copiée à la racine pour la compilation. |
| `template/` | Gabarit d'origine de la revue (`Bare_BIOMATH.tex`). La classe `IEEEtran.cls` n'y est plus dupliquée : celle de la racine sert à la compilation. |
| `requirements.txt` | Dépendances Python, versions minimales testées. |
| `references.bib` | Bibliographie. |
| `code/amr_model.py` | Bibliothèque : réseau, EDO, DFE, matrice de nouvelle génération, adjoint, balayage avant–arrière, centralités. |
| `code/run_all.py` | Pilote : scénarios, validations, figures, export des chiffres. |
| `code/check_refs.py` | Contrôle de `references.bib` contre Crossref (par DOI). |
| `code/build_referee_report.py` | Assemble `Rapport_Referees.pdf` à partir de `reviews/`. |
| `reviews/` | Rapports bruts (`referee1-3.txt`), préambule, synthèse et suites. |
| `Rapport_Referees.pdf` | **Document interne** : trois relectures + synthèse + plan d'action. |
| `figures/*.pdf` | Figures vectorielles incluses dans le manuscrit. |
| `results/auto_values.tex` | **Toutes** les valeurs numériques citées dans le texte, sous forme de macros `\v...`. |
| `results/table_parameters.tex`, `results/table_results.tex` | Tables générées. |
| `results/summary.json`, `results/manifest.json` | Mêmes valeurs en JSON ; métadonnées de reproductibilité. |
| `results/state/` | Cache ouvert de l'état complet (`metadata.json` + `arrays.npz`). |
| `proposition_article_biomath.md` | Note de cadrage initiale (historique). |

## Reproduire

```bash
cd code && python3 run_all.py        # ~35 min : tout recalculer
python3 run_all.py --figs            # redessiner les figures depuis le cache
cd .. && latexmk -pdf manuscript.tex
latexmk -pdf supplementary.tex       # deux passes pour résoudre les renvois croisés
latexmk -pdf supplementary.tex
latexmk -pdf manuscript.tex          # une dernière passe stabilise les renvois
```

Les deux documents se citent mutuellement par `xr-hyper` : le manuscrit renvoie
aux sections `S1`–`S11` du supplément, le supplément aux théorèmes du manuscrit.
Compiler l'un puis l'autre puis le premier à nouveau suffit à stabiliser les
numéros ; `latexmk` seul ne suffit pas, car la dépendance passe par les `.aux`.

Dépendances : NumPy, SciPy, Matplotlib. Toutes les graines aléatoires sont
fixées (`amr_model.SEED`), ainsi que `SOURCE_DATE_EPOCH` : deux exécutions
donnent les mêmes chiffres **et** des PDF de figures identiques octet à octet.

Le cache d'état (`results/state/`) est au format ouvert JSON + NumPy compressé
(`.npz`), pas au pickle. Le fichier `results/manifest.json` est régénéré à
chaque exécution et liste les versions des dépendances, la graine et les
artefacts produits.

**Règle du projet — normalisation.** Aucune grandeur brute ne va dans une figure
ou une table. Les dénominateurs sont définis une seule fois, dans
`code/run_all.py` : `patient_days()`, `per_1000_pd()`, `pct_beds()`.
Charges cumulées **par 1000 journées-patients à risque** (dénominateur de la
surveillance des infections associées aux soins et de la déclaration d'usage
antibiotique) ; effectifs instantanés en **% des lits occupés** (prévalence
ponctuelle) ; comparaisons entre catégories avec le dénominateur **propre à
chaque catégorie**, donc en densité ; effort de contrôle en **fraction de son
plafond**. Les nombres de reproduction, réductions, parts et erreurs relatives
sont déjà sans dimension. Les choix sont justifiés dans la section méthodes du
manuscrit (§VI-A, « Units in which results are reported »).

Contrôle d'invariance : un changement d'échelle commun ne doit déplacer ni un
taux de victoire, ni une $p$-valeur, ni une corrélation. Vérifié sur la
comparaison appariée — `p` et corrélations identiques au chiffre près avant et
après normalisation.

**Règle du projet** : aucun nombre n'est saisi à la main dans `manuscript.tex`.
Le texte n'utilise que les macros de `results/auto_values.tex`. Après toute
modification du modèle ou des paramètres, relancer `run_all.py` puis recompiler.

## Modèle

Par service $i$ : $S_i$ (susceptible), $A_i$ (susceptible **exposé aux
antibiotiques**, acquisition amplifiée par $\sigma>1$), $C_i$ (colonisé),
$I_i$ (infecté). Les services échangent des patients via un graphe de transferts
**équilibré en flux**, donc l'occupation $N_i \equiv \bar N_i$ est exactement
conservée. Deux contrôles : $u_i$ (stewardship, $A\to S$) et $v_i$
(hygiène/isolement, réduction de la transmission par $1-\varepsilon v_i$).

Point de modélisation décisif : l'exposition aux antibiotiques est un
**modificateur de susceptibilité**, pas une source de colonisation. Un terme
source $\theta q A_i$ dans $\dot C_i$ (comme dans la version initiale du
brouillon) détruit l'équilibre sans maladie et invalide toute l'analyse de
seuil.

## Résultats acquis

Analytiques : bonne position et invariance du simplexe ; DFE unique et positif
via M-matrice ; $\mathcal{R}_0$ explicite ; **stabilité globale du DFE pour
$\mathcal{R}_0<1$ sans condition auxiliaire** (via la décroissance monotone de
$A-A^0$) ; persistance uniforme et équilibre endémique pour
$\mathcal{R}_0>1$ ; unicité et bifurcation transcritique directe pour $n=1$ ;
existence et caractérisation PMP du contrôle optimal, avec adjoint sur le
**graphe renversé**.

Numériques (hôpital synthétique, 20 services, 518 lits) : $\mathcal{R}_0=2{,}273$ ;
hygiène seule $0{,}909$, stewardship au plafond admissible $1{,}666$, plancher de
stewardship $\mathcal{R}_0^\infty=1{,}003$ ; à budget égal, l'optimum dynamique
évite 52,8 % des journées-patients infectés contre 30,6 % (uniforme),
32,7 % (ciblage par flux) et 46,5 % (ciblage par risque).

Validations : conservation d'occupation $1{,}3\times10^{-13}$ ; ordre RK4 4,00 ;
accord signe($\mathcal{R}_0-1$)/signe($s(F-V)$) 100 % sur 400 jeux de paramètres ;
équilibre endémique en forme close vs simulation à 6 décimales ; 500/500 jeux
supercritiques localement stables ; 40/40 perturbations de l'optimum dégradent
le coût.

## Relecture interne : trois rondes

Rapports complets, synthèse et suites : `Rapport_Referees.pdf`.

**Première ronde** — trois relecteurs indépendants, révision majeure à
l'unanimité. Blocs A, B et C traités (détail en §5–7 du rapport). Deux erreurs
de fond trouvées deux fois par des voies différentes : la remarque de dilution
et l'argument sur le stewardship.

**Seconde ronde** — trois relecteurs neufs, chacun recevant son propre rapport
précédent et devant rendre un verdict point par point avant de relire le
matériel neuf. Les deux rapporteurs mathématiques concluent à une révision
**mineure** ; le rapporteur numérique à une révision **majeure**, et il a
raison.

Le fait marquant : **trois énoncés faux avaient été introduits par les
corrections de la première ronde**, et trois défauts se trouvaient dans le code
écrit entre les deux rondes.

| Ce qui était cassé | Diagnostic | Réparation |
|---|---|---|
| Théorème de stabilité globale | En élargissant l'hypothèse de $u\equiv u^0$ à $u\ge u^0$, deux conclusions sur trois deviennent fausses ($A^0$ se déplace de 7,2 patients) | Découpé par hypothèse |
| « $\mathcal{R}_0$ affine en $\sigma$ » | C'est la *matrice* qui est affine, pas son rayon spectral | Énoncé de monotonie + observation numérique |
| « Les transferts ne raccourcissent pas le séjour colonisé » | Faux dès que les $a_i$ diffèrent : 12,3 → 9,8 jours | Distinction temps pondéré / brut ; invariance promue en corollaire |
| Rééquilibrage stochastique des services | Second processus de transfert : 18 patients/j de brassage comptable, croissant quand on raffine | Tirage de **circulations entières** (268 cycles) : effectif conservé par construction |
| « Nombres aléatoires communs » | N'existaient pas (corrélations ≈ 0) : `rng.poisson` consomme un nombre variable de tirages | Transformation inverse sur un tableau d'uniformes partagé (corrélations 0,42–0,61) |
| Contre-factuel sans transferts | Annuler $G$ allonge le séjour de 10 à 25 j en réanimation | Les deux contre-factuels calculés : à séjour apparié les transferts **augmentent** $\mathcal{R}_0$ de 5,6 % |

**La caution principale, précisée** (état à l'issue de la ronde 2 ; la ronde 3
l'a ensuite levée, voir plus bas). Avec un appariement partiel et 100
réalisations : contrôler vaut mieux que ne rien faire dans 100 % des
réalisations appariées ; l'optimum bat l'uniforme et le ciblage par flux (72 %
et 76 %, $p = 3{,}3\cdot10^{-9}$) ; contre le ciblage par risque il ne gagne que
57 % ($p = 0{,}29$). Ma formulation précédente généralisait à partir de la seule
comparaison qui la soutenait — le code calculait les deux autres taux sans les
citer. Les trois sont désormais cités, et le recadrage manquant est ajouté : les
contrôles sont appliqués en **boucle ouverte**.

**Troisième ronde** — trois relecteurs neufs à nouveau. Les deux rapporteurs
mathématique et de positionnement concluent à une révision **mineure**, le
second annonçant qu'il recommandera l'acceptation si sa liste est soldée. Même
schéma qu'à la ronde 2, à amplitude réduite : la phrase que la ronde 2 avait
déclarée fausse survivait *verbatim* dans la preuve de stabilité globale, et
deux énoncés neufs étaient faux à $\sigma=1$ — cas non marginal, puisque le
plancher de stewardship est précisément $\mathcal{R}_0$ à $\sigma=1$.

| Ce qui était cassé (ronde 3) | Réparation |
|---|---|
| La preuve de `thm:gas` contredisait son propre énoncé trois lignes plus bas | Paragraphe de stabilité de Lyapunov déplacé dans la branche $u\equiv u^0$ ; préfacteur multiplicatif sur $[0,t_0]$ démontré ; borne bilatérale par variation de la constante ; l'appel numérique remplacé par $\dot A=-(u-u^0)\odot A^0$ |
| `cor:invariance` énoncé avec des hypothèses plus faibles que celles utilisées | $u^0_i\equiv u^0$ ajouté (c'est ce qui fait de $k_i$ un scalaire) |
| Non-atteinte de l'infimum dans `prop:floor` fausse à $\sigma=1$ | Cas dégénéré énoncé ; monotonie **stricte** pour $\sigma>1$ démontrée via la sous-matrice principale $\mathcal{K}_{JJ}$ (vérifié : décroissance stricte dans les 20 services, nulle à $10^{-16}$ près à $\sigma=1$) |
| Isolement de $E_0$ invoqué mais jamais démontré (ouvert depuis la ronde 1) | Démontré en deux étapes : croissance non bornée de $\varpi^\top y$ le long de toute orbite complète, puis unicité de l'orbite bornée complète du système affine hurwitzien au bord |
| Multiplicateur normal attribué à l'absence de contrainte d'état | Réattribué à l'état final libre sans coût terminal, et déplacé dans `thm:pmp` |
| Convention $\mathcal{R}_0/\mathcal{R}_0^{\text{eff}}$ violée huit fois | Convention supprimée : $\mathcal{R}_0(u^0,v^0)$ porte toujours son niveau de contrôle |
| « une marge similaire » comparait 0,32 % à 9,1 % | Deux marges, avec leurs tailles réelles, et la seconde reconnue comme une seule inégalité lue dans deux coordonnées |
| $p=0{,}29$ calculé et non imprimé ; l'IQR servait de test | $p$ et médiane imprimés, phrase sur l'IQR supprimée |
| Forme des contrôles décrite en prose (« pic vers le milieu ») | Pics et parts mesurés et exportés en macros : réanimation $t=38$ (stewardship) et $t=0$ (hygiène), hors réanimation $t=122$ et $t=127$ |
| Figures non comparables octet à octet | `SOURCE_DATE_EPOCH` fixé : les huit PDF sont identiques d'une exécution à l'autre |
| `cycle_decomposition` bloquait indéfiniment dès $\Phi$ multiplié par 16 | Tolérance rendue **relative**, arête d'impasse supprimée, garde-fou d'itérations. Identique au bit près à l'échelle 1, tient jusqu'à l'échelle 256 |
| L'appariement CRN n'était fait qu'à moitié : les **compositions** des groupes déplacés étaient tirées par `multivariate_hypergeometric`, à consommation dépendante du vivier | Chaîne conditionnelle hypergéométrique en transformation inverse, trois uniformes par nœud. Corrélation 0,667 → 0,89, écart-type apparié 166 → 76 |
| Le balayage avant–arrière rendait la main silencieusement au plafond d'itérations | Avertissement + indicateur de convergence ; 1 tirage de robustesse sur 40 est effectivement non convergé et désormais écarté |
| Le manuscrit se protégeait faute d'avoir raffiné le pas de saut | Expérience faite (128 réalisations × 4 pas) : le biais ne décroît pas quand le pas diminue, donc ce n'est pas une erreur de discrétisation |

**Le retournement de la ronde 3.** Le résultat nul des rondes 2 et 3 — « contre
le ciblage par risque, l'optimum ne gagne pas » — n'était pas un fait
épidémiologique mais un artefact d'estimateur mal apparié. Avec les compositions
couplées et 200 réalisations, l'optimum bat le ciblage par risque dans 64 % des
réalisations appariées, $p = 4{,}1\cdot10^{-7}$. Ce qui subsiste est une mesure
et non une caution : avantage apparié de 29 journées-patients (erreur-type 5,
intervalle à 95 % de 18 à 40), soit 4,0 à 8,6 % de la charge résiduelle, contre
un écart déterministe de 43 — l'hôpital bruité rend presque tout, mais pas tout,
de ce que promet la comparaison en champ moyen. Le balayage en taille, désormais
à trois tailles jusqu'à 8288 lits, donne un écart au modèle déterministe qui
tombe de 33 ± 3 % à 1 ± 1 %.

État : manuscrit **14 pages** + supplément **16 pages**, `EXIT=0` pour les deux,
0 référence non résolue, 0 `Overfull`, 0 avertissement. Bibliographie
**61 entrées**, toutes vérifiées par DOI, dont 25 citées dans le manuscrit et le
reste dans le supplément, **chacune avec son DOI en fin d'entrée** comme la revue
l'exige.

## Ce que disent les consignes de la revue

Relevé le 2026-08-20 sur la page *Submissions* de BIOMATH. Points qui engagent
le manuscrit :

- **Aucune limite de pages n'est annoncée.** La cible de 12 pages était donc la
  nôtre, pas celle de la revue. Les consignes demandent en revanche que le
  contenu très technique (« complex proofs, experimental descriptions,
  datasets ») soit présenté **en annexes**. Notre supplément est un document
  séparé ; le basculer en annexes du même fichier est une décision à prendre.
- **Le DOI de chaque référence qui en a un est obligatoire, sur une ligne à part
  en fin d'entrée.** Nous l'avions désactivé pour gagner de la place : rétabli,
  au prix d'une page.
- **Style bibliographique libre** pourvu qu'il soit cohérent — `ieee` convient.
- **Première soumission : un PDF seulement.** Les sources (figures, tables,
  bibliographie) sont demandées à l'acceptation, en **un seul fichier zip**.
- **Trois à six rapporteurs suggérés** dans le champ « Comments for the Editor ».
  À préparer.
- Exposition accessible **hors de la discipline des auteurs**, et introduction
  énonçant explicitement la contribution et sa portée pour les problèmes
  ouverts — les deux sont satisfaits en l'état.
- Contrôle anti-plagiat Turnitin iThenticate ; licence CC BY 4.0, droits
  conservés par les auteurs ; pas de frais de publication.

## Format du manuscrit et cache ouvert

Le manuscrit est revenu à deux documents, corps et matériel supplémentaire liés
par `xr-hyper`. Le supplément renumérote ses sections, figures, tables et
équations en `S1`, `S2`… : sans cela les deux documents numérotent leurs
sections `I`, `II`, `III` et « Section~II » désigne deux choses différentes.
Chaque énoncé du corps sans preuve porte un renvoi
« *Proof:* Supplementary Material, Section~S… ».

Le cache n'est plus un `pickle` mais un format ouvert, `results/state/` =
`metadata.json` + `arrays.npz`, doublé d'un `results/manifest.json` qui
enregistre la graine, `SOURCE_DATE_EPOCH`, la version de Python, celles de
NumPy, SciPy et Matplotlib, et la liste des artefacts produits. Un lecteur peut
donc inspecter l'état sans exécuter de code — un `pickle` s'exécute à
l'ouverture — et vérifier dans quel environnement les chiffres ont été obtenus.
L'ancien `state.pkl` est encore lu s'il traîne, avec un avertissement de
dépréciation, puis migré.

## Historique : mise au format 12 pages

Le manuscrit est passé de 28 à 12 pages sans perdre un seul énoncé : les
quatorze théorèmes, propositions, lemmes et corollaires sont tous encore là, et
les seize preuves aussi. Ce qui a changé, c'est où elles se trouvent.

Restent dans le manuscrit les résultats et les **preuves qui portent la
nouveauté** : le lemme de contrôle monotone de la classe exposée et le théorème
de stabilité globale, puisque c'est précisément là que la sous-linéarité
structurelle habituelle fait défaut et que l'argument de comparaison la
remplace. Restent aussi les énoncés de tous les autres résultats, la
caractérisation de Pontryagin, la table des résultats et la figure du modèle.

Partent au supplément les preuves de routine (bonne position, DFE, M-matrices,
$\mathcal{R}_0$, stabilité locale, persistance, existence, PMP), le modèle à un
service, la validation numérique, la construction du schéma stochastique, les
études de sensibilité et de robustesse, la discussion sur la centralité, le
positionnement bibliographique détaillé, la notation, les paramètres et sept des
huit figures.

Deux vérifications systématiques ont accompagné le découpage : aucun `\label`
d'énoncé, de figure ou de table n'a disparu, et aucune macro `\v...` n'est
utilisée sans être définie dans `results/auto_values.tex`. La règle « aucun
nombre saisi à la main » tient donc dans les deux documents.

## À faire avant soumission

1. ~~Vérifier chaque référence~~ **fait** : les 61 entrées ont été contrôlées
   contre Crossref (`python3 code/check_refs.py ../references.bib`, rapport
   « 0 entries need attention »). Chaque entrée porte désormais son DOI vérifié.
   Les écarts jugés bénins (noms d'imprint Springer, sous-titres absents des
   fiches de livres, date d'enregistrement DOI antérieure au copyright) sont
   consignés dans le dictionnaire `ACCEPTED` du script, avec leur motif.
   **Restent non vérifiables par métadonnées** : les localisateurs internes
   (chapitres, numéros de théorèmes) des ouvrages. Ceux dont je n'étais pas
   sûr ont été retirés du texte ; subsistent `berman1979` ch. 6 (M-matrices),
   `vandendriessche2002` th. 2 et `hairer1993` ch. II — à confirmer sur les
   exemplaires.
2. ~~Citer des articles récents de *BIOMATH*~~ **fait** : trois articles, tous
   vérifiés par DOI et cités là où ils servent l'argument —
   `olufadewa2026` (superspreaders des infections nosocomiales par analyse de
   réseau, à l'échelle des individus et des fomites : complément direct de notre
   échelle « service »), `guerouah2026` (contrôle optimal tenant compte de la
   structure de bifurcation), `rempala2023` (équivalence action de masse /
   réseau de Poisson, qui justifie l'hypothèse de mélange homogène **dans** un
   service alors que la structure **entre** services est explicite). S'y ajoute
   `diouf2014` (Diouf, Iggidr & Sy, *BIOMATH* 3(1):1407211), cité à l'endroit où
   l'on construit le poids de Lyapunov : même stratégie de preuve pour un modèle
   à deux stades infectés, structurellement proche de la cascade colonisé →
   infecté utilisée ici.
3. ~~Mettre au gabarit de la revue~~ **fait** : IEEEtran `[11pt,a4paper,conference]`,
   deux colonnes, figures et tables en flottants pleine largeur (`figure*`,
   `table*`), formules redécoupées pour la colonne étroite, `IEEEkeywords`.
   **Le résumé a été réécrit sans mathématiques ni symboles**, comme l'exige la
   revue (« DO NOT USE SPECIAL CHARACTERS, SYMBOLS, OR MATH IN YOUR TITLE OR
   ABSTRACT »). Compile : `EXIT=0`, 0 référence non résolue, 0 `Overfull \hbox`.
4. Soumission : la revue ne demande **qu'un PDF** en première soumission ; les
   sources LaTeX (figures, tables, bibliographie) en un seul ZIP à l'acceptation.
   Prévoir 3 à 6 rapporteurs suggérés dans les commentaires à l'éditeur.
   Délai moyen soumission → publication : 20 semaines ; taux d'acceptation
   23 % (2025).
5. Compléter le paquet : déclarations (CRediT, conflits, financement, données,
   usage de l'IA) — **faites** — et **dépôt du code (GitHub + Zenodo), qui reste
   le seul point bloquant**. En attendant, les sections Reproducibility et
   Disponibilité des données indiquent l'URL GitHub de développement et annoncent
   un dépôt archivé à l'acceptation.
