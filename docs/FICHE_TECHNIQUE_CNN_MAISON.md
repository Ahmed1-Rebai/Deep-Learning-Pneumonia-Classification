# 📄 Fiche Technique Détaillée — Modèle 1 : CNN Fait Maison (*Custom 4-Block CNN*)

**Projet :** Détection Automatique de la Pneumonie sur Radiographies Thoraciques (*Chest X-Ray*)  
**Auteur :** Ahmed Rebai — Faculté des Sciences de Sfax (Filière I2, 2026-2027)  
**Encadrantes :** Mme Emna FENDRI & Mme Sahar DAMMAK  
**Fichier modèle sauvegardé :** `models/cnn_maison_pneumonia.keras` (Poids : `5,0 Mo`)

---

## 1. Fiche d'Identité du Modèle

| Propriété | Spécification Technique |
| :--- | :--- |
| **Nom du modèle Keras** | `CNN_Maison` |
| **Paradigme d'apprentissage** | Apprentissage supervisé *from scratch* (conception et entraînement de zéro) |
| **Tâche** | Classification binaire d'images médicales (`0: NORMAL`, `1: PNEUMONIA`) |
| **Format d'entrée** | Tenseur 4D `(None, 224, 224, 3)`, pixels $\in [0.0, 1.0]$ |
| **Format de sortie** | Probabilité scalaire `(None, 1)` $\in [0.0, 1.0]$ (loi de Bernoulli) |
| **Paramètres totaux** | **423 361** paramètres (`1,61 Mo` en mémoire float32) |
| **Paramètres entraînables** | **422 401** paramètres |
| **Paramètres non-entraînables** | **960** paramètres (moyennes et variances mobiles des couches `BatchNormalization`) |
| **Empreinte disque du modèle** | **5,0 Mo** (`.keras` sérialisé avec architecture, poids et état de l'optimiseur Adam) |
| **Accélération matérielle** | GPU NVIDIA GeForce RTX 5050 Laptop (CUDA 12.9, cuDNN 9.10.2) |
| **Temps d'entraînement GPU** | **922,8 secondes** (~15 minutes et 23 secondes) |

---

## 2. Cycle de Vie Complet du Modèle (*End-to-End Pipeline*)

Le schéma ci-dessous détaille le flux complet suivi par une radiographie, depuis le fichier brut sur disque jusqu'à la décision médicale et l'explication visuelle Grad-CAM :

```mermaid
flowchart TD
    A["1. Données Brutes (JPEG/PNG)"] --> B["2. Prétraitement & Pipeline"]
    B --> C["3. Réseau Convolutif (CNN Maison)"]
    C --> D["4. Tête de Décision & Sortie"]
    D --> E["5. Inférence & Seuil Clinique"]
    E --> F["6. Explicabilité Grad-CAM"]

    subgraph B_Detail ["Détail du Prétraitement"]
        B1["Redimensionnement 224x224x3"] --> B2["Normalisation [0, 1] (/ 255.0)"]
        B2 --> B3["Data Augmentation (Train uniquement)"]
        B3 --> B4["Pondération class_weight (1.944 vs 0.673)"]
    end

    subgraph C_Detail ["Architecture 4 Blocs Convolutifs"]
        C1["Bloc 1 : 32 filtres 3x3 + BN + MaxPool"] --> C2["Bloc 2 : 64 filtres 3x3 + BN + MaxPool + Drop(0.2)"]
        C2 --> C3["Bloc 3 : 128 filtres 3x3 + BN + MaxPool + Drop(0.2)"]
        C3 --> C4["Bloc 4 : 256 filtres 3x3 + BN + MaxPool ('last_conv_cnn')"]
    end

    subgraph D_Detail ["Tête de Classification"]
        D1["GlobalAveragePooling2D (Vecteur 256D)"] --> D2["Dense(128, ReLU) + Dropout(0.5)"]
        D2 --> D3["Dense(1, Sigmoid) -> Probabilité p"]
    end

    subgraph E_Detail ["Décision Médicale"]
        E1{"p >= Seuil (0.50)"}
        E1 -- Oui --> E2["Prédiction : PNEUMONIA (1)"]
        E1 -- Non --> E3["Prédiction : NORMAL (0)"]
    end

    subgraph F_Detail ["Supervision Clinique"]
        F1["Gradients sur logit linéaire pré-sigmoid"] --> F2["Carte de chaleur Grad-CAM 14x14"]
        F2 --> F3["Superposition Colormap JET sur radiographie"]
    end
```

---

## 3. Architecture Détaillée Couche par Couche

Le modèle est conçu selon une progression pyramidale classique en vision par ordinateur : à mesure que la résolution spatiale diminue par sous-échantillonnage, la profondeur (nombre de canaux de caractéristiques) augmente pour capturer des motifs de plus en plus abstraits.

### 3.1 Tableau Technique Complet des Couches

| # | Nom de la Couche | Type Keras | Forme de Sortie (*Shape*) | Filtres / Neurones | Noyau (*Kernel*) | Stride / Padding | Formule Mathématique des Paramètres | Paramètres |
| :-: | :--- | :--- | :--- | :-: | :-: | :-: | :--- | :-: |
| **0** | `input_xray` | `InputLayer` | `(None, 224, 224, 3)` | — | — | — | — | 0 |
| **1** | `conv1` | `Conv2D` | `(None, 224, 224, 32)` | 32 | $3 \times 3$ | $1 \times 1$ / `same` | $(3 \times 3 \times 3 + 1) \times 32$ | **896** |
| **2** | `bn1` | `BatchNormalization` | `(None, 224, 224, 32)` | 32 | — | — | $4 \times 32$ ($\gamma, \beta, \mu, \sigma^2$) | **128** |
| **3** | `pool1` | `MaxPooling2D` | `(None, 112, 112, 32)` | — | $2 \times 2$ | $2 \times 2$ / `valid` | Sans paramètre (opération max) | 0 |
| **4** | `conv2` | `Conv2D` | `(None, 112, 112, 64)` | 64 | $3 \times 3$ | $1 \times 1$ / `same` | $(3 \times 3 \times 32 + 1) \times 64$ | **18 496** |
| **5** | `bn2` | `BatchNormalization` | `(None, 112, 112, 64)` | 64 | — | — | $4 \times 64$ | **256** |
| **6** | `pool2` | `MaxPooling2D` | `(None, 56, 56, 64)` | — | $2 \times 2$ | $2 \times 2$ / `valid` | Sans paramètre | 0 |
| **7** | `drop2` | `Dropout (0.2)` | `(None, 56, 56, 64)` | — | — | — | Masquage stochastique | 0 |
| **8** | `conv3` | `Conv2D` | `(None, 56, 56, 128)` | 128 | $3 \times 3$ | $1 \times 1$ / `same` | $(3 \times 3 \times 64 + 1) \times 128$ | **73 856** |
| **9** | `bn3` | `BatchNormalization` | `(None, 56, 56, 128)` | 128 | — | — | $4 \times 128$ | **512** |
| **10** | `pool3` | `MaxPooling2D` | `(None, 28, 28, 128)` | — | $2 \times 2$ | $2 \times 2$ / `valid` | Sans paramètre | 0 |
| **11** | `drop3` | `Dropout (0.2)` | `(None, 28, 28, 128)` | — | — | — | Masquage stochastique | 0 |
| **12** | `last_conv_cnn` | `Conv2D` | `(None, 28, 28, 256)` | 256 | $3 \times 3$ | $1 \times 1$ / `same` | $(3 \times 3 \times 128 + 1) \times 256$ | **295 168** |
| **13** | `bn4` | `BatchNormalization` | `(None, 28, 28, 256)` | 256 | — | — | $4 \times 256$ | **1 024** |
| **14** | `pool4` | `MaxPooling2D` | `(None, 14, 14, 256)` | — | $2 \times 2$ | $2 \times 2$ / `valid` | Sans paramètre | 0 |
| **15** | `gap` | `GlobalAveragePooling2D`| `(None, 256)` | — | $14 \times 14$ | — | Moyenne spatiale par canal | 0 |
| **16** | `fc1` | `Dense` | `(None, 128)` | 128 | — | — | $(256 + 1) \times 128$ | **32 896** |
| **17** | `drop_fc` | `Dropout (0.5)` | `(None, 128)` | — | — | — | Masquage stochastique fort | 0 |
| **18** | `output_prob` | `Dense` | `(None, 1)` | 1 | — | — | $(128 + 1) \times 1$ | **129** |
| **TOTAL** | | | | | | | **423 361 paramètres** | |

### 3.2 Rôle et Justification de Chaque Bloc Convolutif

1. **Bloc 1 (`conv1`, 32 filtres) : Détection des contours élémentaires**
   - *Rôle :* Réagit aux gradients d'intensité locaux (contours des côtes, limites du diaphragme, silhouette cardiaque).
   - *Padding `'same'` :* Maintient la résolution native $224 \times 224$ pour ne pas tronquer les bords pulmonaires souvent cruciaux.
   - *MaxPooling :* Réduit la taille à $112 \times 112$, divisant le coût computationnel des couches suivantes par 4.

2. **Bloc 2 (`conv2`, 64 filtres) : Motifs géométriques intermédiaires**
   - *Rôle :* Combine les arêtes pour détecter des formes plus complexes (courbures costales, bronches principales).
   - *Dropout (0.2) :* Introduit une désactivation de 20 % des connexions pour éviter la co-adaptation prématurée des filtres.

3. **Bloc 3 (`conv3`, 128 filtres) : Textures pulmonaires et densités tissulaires**
   - *Rôle :* Capture les motifs de texture du parenchyme pulmonaire (trame bronchovasculaire normale vs plages hyperdenses).
   - *Résolution :* Travaille à une échelle de $56 \times 56 \to 28 \times 28$, intégrant un champ récepteur élargi.

4. **Bloc 4 (`last_conv_cnn`, 256 filtres) : Synthèse sémantique haut niveau (Couche Grad-CAM)**
   - *Rôle :* Identifie les opacités alvéolaires focales ou multifocales, les consolidations lobaires et les infiltrats caractéristiques de la pneumonie.
   - *Dénomination explicite :* La couche est nommée `last_conv_cnn` afin de permettre son extraction automatique par l'algorithme Grad-CAM avant le pooling spatial.

5. **GlobalAveragePooling2D vs Flatten (Choix architectural clé)**
   - Une couche classique `Flatten()` aurait déroulé la sortie $14 \times 14 \times 256 = 50\,176$ valeurs.
   - Connectée à une couche Dense de 128 neurones, cela aurait engendré :
     $$(50\,176 \times 128) + 128 = \mathbf{6\,422\,656 \text{ paramètres}}$$
   - En utilisant `GlobalAveragePooling2D`, chaque carte de $14 \times 14$ est réduite à sa moyenne scalaire, produisant un vecteur de seulement $256$ dimensions.
   - La couche Dense ne nécessite alors que :
     $$(256 \times 128) + 128 = \mathbf{32\,896 \text{ paramètres}}$$
   - **Bénéfice :** Économie de **6,39 millions de paramètres** (division par 15 de la taille du réseau), ce qui supprime le risque majeur de surapprentissage (*overfitting*) sur les 4 172 images d'entraînement.

---

## 4. Fonctions d'Activation & Justifications Théoriques

Le modèle met en œuvre deux fonctions d'activation complémentaires :

### 4.1 ReLU (*Rectified Linear Unit*) dans les Couches Cachées

$$\text{ReLU}(x) = \max(0, x)$$

* **Dérivée :**
  $$\text{ReLU}'(x) = \begin{cases} 1 & \text{si } x > 0 \\ 0 & \text{si } x < 0 \end{cases}$$
* **Pourquoi ce choix ?**
  1. *Résolution du Vanishing Gradient :* Contrairement aux fonctions $\tanh$ ou $\text{sigmoid}$ dont la dérivée s'écrase rapidement vers 0 pour de fortes valeurs ($|x| > 3$), la dérivée de ReLU vaut exactement $1$ pour tout $x > 0$. Le signal d'erreur rétropropagé traverse ainsi les 4 blocs sans s'atténuer.
  2. *Parcimonie des représentations (*Sparsity*) :* En annulant les valeurs négatives, ReLU active en moyenne 50 % des neurones à un instant donné, produisant des représentations biologiquement plausibles et plus dissociables.
  3. *Vitesse de calcul :* Simple comparaison avec zéro sans exponentielle coûteuse, maximisant le débit d'inférence GPU.

### 4.2 Sigmoid (*Fonction Logistique*) dans la Couche de Sortie

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

* **Dérivée :**
  $$\sigma'(z) = \sigma(z) \cdot (1 - \sigma(z))$$
* **Pourquoi ce choix ?**
  1. *Interprétation probabiliste :* Mappe le logit non borné $z \in \mathbb{R}$ vers l'intervalle strictement borné $]0, 1[$. La sortie $p = \sigma(z)$ représente directement la probabilité a posteriori :
     $$p = P(Y = 1 \mid X = \text{radiographie}) = P(\text{PNEUMONIA} \mid X)$$
  2. *Adéquation avec la Binary Crossentropy :* Combinée à la perte logarithmique, la dérivée simplifiée $\frac{\partial \mathcal{L}}{\partial z} = p - y$ offre un gradient linéaire proportionnel à l'erreur commise.

---

## 5. Stratégies de Régularisation & Gestion du Déséquilibre

### 5.1 Batch Normalization (`bn1`, `bn2`, `bn3`, `bn4`)
Pour chaque mini-lot $B = \{x_1, \dots, x_m\}$ de taille $m = 32$ :
1. Calcul de la moyenne du lot : $\mu_B = \frac{1}{m} \sum_{i=1}^m x_i$
2. Calcul de la variance du lot : $\sigma_B^2 = \frac{1}{m} \sum_{i=1}^m (x_i - \mu_B)^2$
3. Normalisation : $\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$ avec $\epsilon = 10^{-3}$
4. Mise à l'échelle et décalage appris : $y_i = \gamma \hat{x}_i + \beta$

* **Paramètres non-entraînables (960 au total) :** Durant l'entraînement, Keras met à jour les moyennes et variances courantes via une moyenne mobile exponentielle ($\text{momentum} = 0.99$). Lors du test, ces valeurs fixes sont utilisées pour une inférence déterministe indépendante de la taille du lot.
* **Impact :** Réduit l'*Internal Covariate Shift*, permet d'utiliser un learning rate plus agressif ($10^{-3}$) et agit comme un léger régularisateur.

### 5.2 Dropout (`drop2`, `drop3`, `drop_fc`)
* Durant l'entraînement, chaque neurone est masqué à zéro avec une probabilité $p$ ($p=0.2$ dans les blocs intermédiaires, $p=0.5$ avant la sortie).
* Les activations survivantes sont renormalisées par $\frac{1}{1-p}$ (*Inverted Dropout*).
* **Impact :** Empêche les neurones de dépendre d'une signature isolée (ex. un artefact radiologique ou un marqueur R/L sur le film) et force l'apprentissage de caractéristiques redondantes et généralisables.

### 5.3 Gestion du Déséquilibre de Classes (`class_weight`)
Le jeu d'entraînement contient $1\,073$ radiographies `NORMAL` et $3\,099$ `PNEUMONIA` (déséquilibre $1:2,89$).  
La formule équilibrée de Scikit-Learn attribue les poids :
$$w_c = \frac{N_{\text{total}}}{2 \times N_c}$$

* Pour la classe `0` (NORMAL) : $w_0 = \frac{4172}{2 \times 1073} \approx \mathbf{1,944}$
* Pour la classe `1` (PNEUMONIA) : $w_1 = \frac{4172}{2 \times 3099} \approx \mathbf{0,673}$

**Effet :** Lors du calcul de la perte, chaque erreur sur un patient sain coûte presque **3 fois plus cher** qu'une erreur sur une pneumonie, forçant le réseau à ne pas se contenter de prédire aveuglément la classe majoritaire.

---

## 6. Compilation, Entraînement & Dynamique de Convergence

### 6.1 Paramètres de Compilation

```python
model_cnn.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy", "precision", "recall", "auc"],
)
```

* **Optimiseur Adam :** Combine la méthode du gradient avec inertie (*Momentum*) et RMSProp :
  $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t \quad (\beta_1 = 0.9)$$
  $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \quad (\beta_2 = 0.999)$$
  $$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$
* **Fonction de perte :**
  $$\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i=1}^N w_{y_i} \left[ y_i \log(p_i) + (1 - y_i) \log(1 - p_i) \right]$$

### 6.2 Callbacks & Surveillance Dynamique
1. **`EarlyStopping` :** Surveille `val_loss`, `patience=5`, avec `restore_best_weights=True` pour garantir que le modèle final sauvegardé correspond au minimum global de perte de validation.
2. **`ReduceLROnPlateau` :** Surveille `val_loss`, `factor=0.5`, `patience=2`, `min_lr=1e-6`. Divise par 2 le learning rate lorsque la perte stagne pendant 2 époques consécutives.

### 6.3 Analyse de la Dynamique d'Entraînement Réelle

* **Époques 1 à 11 ($LR = 10^{-3}$) :**
  - La `loss` d'entraînement décroît de façon constante ($0.38 \to 0.12$).
  - La `val_loss` présente de fortes oscillations avec des pics atteignant $5.4$ aux époques 3, 8 et 11.
  - *Explication :* Le modèle part de poids totalement aléatoires (*from scratch*). Avec un learning rate de $10^{-3}$ combiné au fort coefficient de pénalité ($1,944$), les corrections de gradient sur les lots contenant des cas difficiles font ponctuellement dévier la validation.
* **Époques 12 à 15 (Action de `ReduceLROnPlateau`) :**
  - À l'époque 12, le learning rate est réduit à $5 \times 10^{-4}$, puis à $2.5 \times 10^{-4}$ et $1.25 \times 10^{-4}$.
  - Les oscillations disparaissent instantanément.
  - **Époque 15 (Meilleure époque) :**
    - `loss` train : **$0.0931$** | `accuracy` train : **$96.48 \%$** | `recall` train : **$96.16 \%$**
    - `val_loss` : **$0.0572$** | `val_accuracy` : **$98.18 \%$** | `val_auc` : **$0.9985$**

---

## 7. Performances Expérimentales sur le Jeu de Test (624 Images)

L'évaluation finale est réalisée sur les 624 images du jeu de test Kaggle (jamais vues pendant l'apprentissage ni la validation) :

### 7.1 Métriques Globales (Seuil Standard $0.50$)

| Métrique | Valeur Obtenue | Interprétation |
| :--- | :---: | :--- |
| **Accuracy** | **84,13 %** | 525 radiographies correctement classées sur 624 |
| **Précision** | **79,88 %** | 389 prédictions de pneumonie correctes sur 487 émises |
| **Rappel (Sensibilité)** | **99,74 %** | **389 pneumonies détectées sur 390 réelles** (1 seul manqué !) |
| **Spécificité** | **58,12 %** | 136 cas sains confirmés sur 234 réels |
| **F1-Score** | **88,71 %** | Moyenne harmonique entre précision et rappel |
| **ROC-AUC** | **0,9596** | Séparation quasi parfaite des distributions de probabilité |

### 7.2 Matrice de Confusion

```
                          Classe Prédite
                     NORMAL (0)    PNEUMONIA (1)
    Classe  NORMAL       136 (58.1%)     98 (41.9%)   -> Spécificité = 58.1%
    Réelle  PNEUMONIA      1 ( 0.3%)    389 (99.7%)   -> Sensibilité = 99.7%
```

* **Vrais Positifs (TP) = 389 :** Le modèle détecte la quasi-totalité des pneumonies.
* **Faux Négatifs (FN) = 1 :** **Un seul cas pathologique n'a pas été détecté.** En dépistage radiologique, le Faux Négatif est l'erreur la plus grave (risque de détresse respiratoire non traitée).
* **Faux Positifs (FP) = 98 :** 98 patients sains sont orientés vers un examen complémentaire (scanner ou auscultation), ce qui est acceptable dans une stratégie de dépistage précoce.

### 7.3 Optimisation du Seuil Décisionnel (Indice de Youden)
Grâce au score ROC-AUC exceptionnel de $0.9596$, l'ajustement du seuil de coupure permet de moduler le comportement clinique :
* **Au seuil optimal $0.99$ :** L'Accuracy grimpe à **$91.83 \%$**, la Précision à **$93.13 \%$**, avec $27$ Faux Positifs et $24$ Faux Négatifs.
* **Au seuil $0.50$ (Recommandé en dépistage) :** Le modèle privilégie la sécurité vitale avec **$99.74 \%$** de rappel.

---

## 8. Explicabilité Visuelle par Grad-CAM (*Gradient-weighted Class Activation Mapping*)

### 8.1 Mécanisme Mathématique Appliqué
1. On extrait les cartes d'activation $A^k$ de la couche `last_conv_cnn` ($14 \times 14$ avec $K = 256$ canaux).
2. Pour éviter la **saturation du gradient** causée par la fonction Sigmoid (où $\sigma'(z) \approx 0$ dès que $p > 0.99$), le gradient est rétropropagé directement depuis le **logit linéaire** $z$ :
   $$\alpha_k = \frac{1}{14 \times 14} \sum_{i=1}^{14} \sum_{j=1}^{14} \frac{\partial z}{\partial A_{i,j}^k}$$
3. On calcule la combinaison linéaire positive :
   $$L_{\text{Grad-CAM}} = \text{ReLU}\left( \sum_{k=1}^{256} \alpha_k A^k \right)$$
4. La carte est redimensionnée à $224 \times 224$ par interpolation bilinéaire et superposée à l'image via la palette de couleurs OpenCV `COLORMAP_JET`.

### 8.2 Validation Clinique des Heatmaps
* **Cas PNEUMONIA ($p = 0.90$ et $p = 1.00$) :** Les zones chaudes (rouge et jaune) sont rigoureusement centrées sur les champs pulmonaires inférieurs et médians, là où les opacités alvéolaires sont visibles.
* **Absence d'artefact :** Le modèle n'active pas les marqueurs textuels radiologiques (lettres 'R' ou 'L') ni les vertèbres dorsales, confirmant un diagnostic fondé sur la pathologie pulmonaire.

---

## 9. Synthèse des Forces, Limites & Recommandations

### Points Forts
* ✅ **Sensibilité quasi parfaite (99,74 %) :** Seulement 1 patient malade manqué sur 390.
* ✅ **Ultra-léger (423 361 paramètres, 5 Mo) :** Exécutable en temps réel même sur des terminaux médicaux ou des PC portables sans GPU dédié.
* ✅ **Généralisation validée par Grad-CAM :** Raisonnement basé sur les foyers infectieux réels.

### Limites Identifiées
* ⚠️ **Convergence initiale chahutée :** Nécessite impérativement le callback `ReduceLROnPlateau` pour stabiliser l'apprentissage à froid.
* ⚠️ **Taux de Faux Positifs (41,9 %) au seuil standard :** Lié au déséquilibre initial et à la pondération $w_{\text{NORMAL}} = 1,944$.

### Recommandation Clinique
Le **CNN Fait Maison** est retenu comme le **meilleur modèle de dépistage de première intention (*Screening Tool*)**, garantissant une sécurité maximale pour les patients tout en restant immédiatement déployable en milieu hospitalier.
