# 📄 Fiche Technique Détaillée — Modèle 2 : MobileNetV2 (*Transfer Learning & Fine-Tuning*)

**Projet :** Détection Automatique de la Pneumonie sur Radiographies Thoraciques (*Chest X-Ray*)  
**Auteur :** Ahmed Rebai — Faculté des Sciences de Sfax (Filière I2, 2026-2027)  
**Encadrantes :** Mme Emna FENDRI & Mme Sahar DAMMAK  
**Fichier modèle sauvegardé :** `models/mobilenetv2_pneumonia.keras` (Poids : `23 Mo`)

---

## 1. Fiche d'Identité du Modèle

| Propriété | Spécification Technique |
| :--- | :--- |
| **Nom du modèle Keras** | `MobileNetV2_TL` |
| **Paradigme d'apprentissage** | *Transfer Learning* (Apprentissage par transfert) + *Fine-Tuning* en 2 phases |
| **Base pré-entraînée (*Backbone*)** | MobileNetV2 entraîné sur la base ImageNet-1k (1,4 million d'images, 1 000 classes) |
| **Tâche** | Classification binaire d'images médicales (`0: NORMAL`, `1: PNEUMONIA`) |
| **Format d'entrée** | Tenseur 4D `(None, 224, 224, 3)`, pixels $\in [0.0, 1.0]$ |
| **Couche d'adaptation intégrée** | `Rescaling(scale=2.0, offset=-1.0)` mappant automatiquement vers $[-1.0, 1.0]$ |
| **Format de sortie** | Probabilité scalaire `(None, 1)` $\in [0.0, 1.0]$ |
| **Paramètres totaux** | **2 427 201** paramètres (`9,26 Mo` en mémoire float32) |
| **Phase 1 (Base gelée)** | **166 657** paramètres entraînables (tête seule) / **2 260 544** gelés |
| **Phase 2 (Fine-Tuning)** | **30 dernières couches dégelées** (hors `BatchNormalization`) avec $LR = 10^{-5}$ |
| **Empreinte disque du modèle** | **23 Mo** (`.keras` sérialisé avec architecture, backbone et état de l'optimiseur) |
| **Accélération matérielle** | GPU NVIDIA GeForce RTX 5050 Laptop (CUDA 12.9, cuDNN 9.10.2) |
| **Temps d'entraînement GPU** | **888,0 secondes** (~14 minutes et 48 secondes au total pour les 2 phases) |

---

## 2. Cycle de Vie Complet du Modèle (*End-to-End Pipeline*)

Le schéma ci-dessous illustre le flux en deux temps de MobileNetV2, de l'adaptation des données jusqu'au fine-tuning et à l'explicabilité Grad-CAM :

```mermaid
flowchart TD
    A["1. Données Brutes (JPEG/PNG)"] --> B["2. Adaptation & Prétraitement"]
    B --> C["3. Phase 1 : Extraction de Caractéristiques"]
    C --> D["4. Phase 2 : Fine-Tuning Partiel"]
    D --> E["5. Inférence & Seuil Clinique"]
    E --> F["6. Explicabilité Grad-CAM"]

    subgraph B_Detail ["Prétraitement & Adaptation"]
        B1["Redimensionnement 224x224x3"] --> B2["Normalisation [0, 1] (/ 255.0)"]
        B2 --> B3["Couche Rescaling Keras : [-1, 1]"]
        B3 --> B4["Data Augmentation (Train) & class_weight"]
    end

    subgraph C_Detail ["Phase 1 (Époques 1 à 8)"]
        C1["Backbone MobileNetV2 GELÉ (154 couches)"] --> C2["Entraînement de la tête seule (Adam LR=1e-3)"]
        C2 --> C3["Convergence rapide : Val Acc > 94% dès l'époque 1"]
    end

    subgraph D_Detail ["Phase 2 (Époques 9 à 14)"]
        D1["Dégel des 30 dernières couches de MobileNetV2"] --> D2["Maintien des BatchNormalization GELÉES"]
        D2 --> D3["Fine-Tuning fin (Adam LR=1e-5)"]
        D3 --> D4["Arrêt EarlyStopping à l'époque 14 (Meilleur modèle : Ép. 9)"]
    end

    subgraph E_Detail ["Décision & Métriques Test"]
        E1{"p >= 0.50"}
        E1 -- Oui --> E2["PNEUMONIA (1) - Rappel = 99.23%"]
        E1 -- Non --> E3["NORMAL (0)"]
    end

    subgraph F_Detail ["Supervision Clinique"]
        F1["Gradients sur couche 'out_relu' (7x7x1280)"] --> F2["Calcul sur Logits Linéaires"]
        F2 --> F3["Cartes d'activation anatomiques des lobes"]
    end
```

---

## 3. Fondements Théoriques de l'Architecture MobileNetV2

MobileNetV2 (introduit par Sandler et al., Google, 2018) est conçu pour offrir une puissance de représentation comparable aux grands réseaux (VGG, ResNet) avec une complexité computationnelle radicalement réduite. Il repose sur deux innovations majeures :

### 3.1 Convolutions Séparables en Profondeur (*Depthwise Separable Convolutions*)

Une convolution 2D standard transforme un tenseur d'entrée $H \times W \times C_{\text{in}}$ en un tenseur $H \times W \times C_{\text{out}}$ à l'aide de filtres de taille $D_k \times D_k$ (typiquement $3 \times 3$).

* **Coût d'une convolution standard :**
  $$\text{Coût}_{\text{standard}} = H \times W \times C_{\text{in}} \times C_{\text{out}} \times D_k \times D_k$$

MobileNetV2 divise cette opération en deux étapes séquentielles :
1. **Depthwise Convolution :** On applique un seul filtre $D_k \times D_k$ par canal d'entrée sans mélanger les canaux ($C_{\text{in}}$ filtres au total).  
   $$\text{Coût}_{\text{depthwise}} = H \times W \times C_{\text{in}} \times D_k \times D_k$$
2. **Pointwise Convolution ($1 \times 1$) :** Une convolution $1 \times 1$ recombine linéairement les canaux résultants vers $C_{\text{out}}$ canaux de sortie.  
   $$\text{Coût}_{\text{pointwise}} = H \times W \times C_{\text{in}} \times C_{\text{out}}$$

* **Facteur de réduction computationnelle :**
  $$\text{Gain} = \frac{\text{Coût}_{\text{depthwise}} + \text{Coût}_{\text{pointwise}}}{\text{Coût}_{\text{standard}}} = \frac{D_k^2 + C_{\text{out}}}{D_k^2 \times C_{\text{out}}} = \frac{1}{C_{\text{out}}} + \frac{1}{D_k^2}$$

Pour des filtres $3 \times 3$ ($D_k = 3$) et un nombre de canaux élevé ($C_{\text{out}} \ge 64$), ce rapport vaut environ :
$$\text{Gain} \approx \frac{1}{9} \approx \mathbf{0,11}$$
👉 **Le coût en calculs et en paramètres est divisé par près de 9** par rapport à un CNN standard de même capacité !

---

### 3.2 Blocs Résiduels Inversés avec Goulot d'Étranglement Linéaire (*Inverted Residuals & Linear Bottlenecks*)

Dans un bloc résiduel classique (ResNet), l'information passe d'une dimension large vers une dimension étroite (goulot), puis est ré-élargie (*large $\to$ narrow $\to$ large*).  
MobileNetV2 inverse ce paradigme (*narrow $\to$ wide $\to$ narrow*) :

```
Tenseur d'entrée (basse dimension, ex. k canaux)
      │
      ▼  [Pointwise Conv 1x1 + BatchNorm + ReLU6] (Expansion par facteur t = 6)
Espace élargi (haute dimension, 6k canaux)
      │
      ▼  [Depthwise Conv 3x3 + BatchNorm + ReLU6] (Filtrage spatial)
Cartes filtrées (6k canaux)
      │
      ▼  [Pointwise Conv 1x1 + BatchNorm + AUCUNE ACTIVATION (Linéaire)] (Projection)
Tenseur de sortie (basse dimension, k' canaux)
      │
     [+] ──> Connexion résiduelle directe (si stride = 1 et k == k')
```

* **Pourquoi une sortie Linéaire (*Linear Bottleneck*) ?**  
  Les auteurs ont démontré théoriquement que l'application d'une non-linéarité (comme ReLU) dans un espace de basse dimension détruit inévitablement de l'information (car elle tronque toutes les valeurs négatives à zéro). En conservant une projection strictement linéaire en sortie de bloc, MobileNetV2 préserve l'intégrité du collecteur d'information (*manifold of interest*).

---

## 4. Fonctions d'Activation Utilisées & Spécificités

### 4.1 ReLU6 au Cœur de MobileNetV2

$$\text{ReLU6}(x) = \min(\max(0, x), 6)$$

* **Pourquoi borner à 6 ?**  
  Dans les architectures destinées au déploiement embarqué (processeurs mobiles, DSP, TPU en virgule fixe 8-bit ou 16-bit), une fonction d'activation non bornée comme $\text{ReLU}(x) = \max(0, x)$ peut saturer la dynamique de quantification numérique. En saturant à $6$, le réseau apprend des représentations qui ne perdent aucune précision lors du passage en quantification INT8.

### 4.2 Linear Bottleneck (Activation Linéaire)
* Utilisée à chaque sortie de bloc résiduel inversé : $f(x) = x$.
* Préserve les caractéristiques géométriques fines avant leur sommation résiduelle.

### 4.3 Tête de Classification : ReLU & Sigmoid
* **ReLU dans `fc1_tl` (128 neurones) :** Active de manière non-linéaire la combinaison des 1 280 caractéristiques globales extraites par le backbone.
* **Sigmoid dans `output_prob` (1 neurone) :** Produit la probabilité médicale finale $p \in [0, 1]$.

---

## 5. Architecture Détaillée Couche par Couche & Décompte des Paramètres

### 5.1 Décomposition Globale

Le modèle est composé d'une couche d'adaptation, du backbone MobileNetV2 complet, et d'une tête de classification binaire personnalisée :

| Bloc / Étage | Nom Keras | Forme de Sortie (*Shape*) | Type d'Opération | Paramètres | Statut Phase 1 | Statut Phase 2 |
| :--- | :--- | :---: | :--- | :-: | :-: | :-: |
| **Entrée** | `input_xray` | `(None, 224, 224, 3)` | Entrée d'image RGB | 0 | — | — |
| **Adaptation** | `mobilenet_rescale` | `(None, 224, 224, 3)` | $2.0 \times x - 1.0$ | 0 | Non-entraînable | Non-entraînable |
| **Backbone (154 couches)** | Couches 1 à 124 | Diverses formes | Convolutions séparables | 1 547 200 | **Gelées** | **Gelées** |
| **Backbone (30 dernières couches)** | Couches 125 à 154 | Jusqu'à `(None, 7, 7, 1280)` | Inverted Residuals fins | 713 344 | **Gelées** | **Dégelées** (hors BN) |
| **Dernière Conv Backbone** | `out_relu` (Couche 154) | `(None, 7, 7, 1280)` | Activation ReLU6 | 0 | Cible Grad-CAM | Cible Grad-CAM |
| **Global Pooling** | `gap_tl` | `(None, 1280)` | Moyenne spatiale $7 \times 7$ | 0 | — | — |
| **Régularisation BN** | `bn_tl` | `(None, 1280)` | BatchNormalization | **5 120** | **Entraînable** | **Entraînable** |
| **Régularisation Dropout** | `drop1_tl` | `(None, 1280)` | Dropout rate = 0.3 | 0 | — | — |
| **Couche Dense Cachée** | `fc1_tl` | `(None, 128)` | Dense + ReLU | **164 096** | **Entraînable** | **Entraînable** |
| **Régularisation Dropout** | `drop2_tl` | `(None, 128)` | Dropout rate = 0.2 | 0 | — | — |
| **Couche de Sortie** | `output_prob` | `(None, 1)` | Dense + Sigmoid | **129** | **Entraînable** | **Entraînable** |
| **TOTAL** | | | | **2 427 201** | **166 657 Entr.** | **~880 000 Entr.** |

---

## 6. Stratégie d'Entraînement en Deux Phases

Le modèle a été entraîné selon le protocole de pointe pour l'adaptation de modèles pré-entraînés sur des tâches médicales spécialisées :

```mermaid
timeline
    title Déroulement Chronologique des 2 Phases d'Entraînement MobileNetV2
    Phase 1 : Époques 1 à 8 : Backbone gelé (154 couches)
            : Optimiseur Adam (lr = 1e-3)
            : Adaptation de la tête de classification
            : Val Accuracy atteint 96.74 %
    Transition : Recompilation : Dégel des 30 dernières couches
               : Préservation des BatchNormalization gelées
               : Passage au learning rate réduit (lr = 1e-5)
    Phase 2 : Époques 9 à 14 : Fine-tuning délicat des filtres
            : Meilleur modèle obtenu à l'Époque 9 (val_loss = 0.0725)
            : EarlyStopping déclenché à l'Époque 14
```

### 6.1 Phase 1 : Extraction de Caractéristiques (*Feature Extraction* — Époques 1 à 8)
* **Objectif :** Aligner les poids initialisés aléatoirement de la nouvelle tête de classification (`fc1_tl` et `output_prob`) sans détruire les filtres génériques puissants de MobileNetV2.
* **Configuration :**
  ```python
  base_model.trainable = False
  model_tl.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), ...)
  ```
* **Résultat marquant :** Dès l'époque 1, le modèle atteint **$94,44 \%$ de validation accuracy**, prouvant que les primitives visuelles apprises sur ImageNet (bords, textures, contrastes) sont immédiatement transférables aux radiographies.

### 6.2 Phase 2 : Ajustement Fin (*Fine-Tuning* — Époques 9 à 14)
* **Objectif :** Spécialiser les filtres convolutifs de haut niveau aux particularités de l'imagerie thoracique pédiatrique (opacités du parenchyme, consolidation bronchique).
* **Règle d'or appliquée (Gestion des couches `BatchNormalization`) :**
  ```python
  base_model.trainable = True
  for layer in base_model.layers[:-30]:
      layer.trainable = False
  for layer in base_model.layers[-30:]:
      if isinstance(layer, layers.BatchNormalization):
          layer.trainable = False  # IMPÉRATIF : Ne pas dérégler la moyenne/variance ImageNet
  ```
  *Pourquoi ?* Si l'on dégèle les couches `BatchNormalization` sur un jeu de données restreint avec des statistiques différentes d'ImageNet, les estimations $\mu$ et $\sigma^2$ se dérèglent, ce qui dégrade l'ensemble des représentations apprises.
* **Taux d'apprentissage réduit ($10^{-5}$) :** Un pas d'apprentissage 100 fois plus faible qu'en Phase 1 permet d'effectuer de légers ajustements sans "catastrophic forgetting".
* **Meilleure performance atteinte (Époque 9) :**
  - `val_loss = 0.0725` | `val_accuracy = 97.41 %` | `val_auc = 0.9959`
* L'`EarlyStopping` interrompt la Phase 2 à l'époque 14 et restaure automatiquement les poids optimaux de l'époque 9.

---

## 7. Performances Expérimentales sur le Jeu de Test (624 Images)

### 7.1 Métriques Globales (Seuil Standard $0.50$)

| Métrique | Valeur Obtenue | Comparaison vs CNN Maison |
| :--- | :---: | :---: |
| **Accuracy** | **83,01 %** (518 / 624) | CNN Maison : 84,13 % |
| **Précision** | **78,98 %** (387 / 490) | CNN Maison : 79,88 % |
| **Rappel (Sensibilité)** | **99,23 %** (387 / 390) | CNN Maison : 99,74 % |
| **Spécificité** | **55,98 %** (131 / 234) | CNN Maison : 58,12 % |
| **F1-Score** | **87,95 %** | CNN Maison : 88,71 % |
| **ROC-AUC** | **0,9577** | CNN Maison : 0,9596 |
| **Faux Négatifs (FN)** | **3 cas manqués** | **CNN Maison : 1 seul cas manqué** |
| **Faux Positifs (FP)** | **103 cas sains classés malades** | CNN Maison : 98 cas |

### 7.2 Matrice de Confusion Détaillée

```
                          Classe Prédite
                     NORMAL (0)    PNEUMONIA (1)
    Classe  NORMAL       131 (56.0%)    103 (44.0%)   -> Spécificité = 56.0%
    Réelle  PNEUMONIA      3 ( 0.8%)    387 (99.2%)   -> Sensibilité = 99.2%
```

* Le modèle détecte **387 cas de pneumonie sur 390**, confirmant une sensibilité clinique de très haut niveau ($> 99 \%$).
* Les 3 Faux Négatifs correspondent à des cas très discrets d'infiltrat débutant où la consolidation alvéolaire est minime.

---

## 8. Explicabilité Visuelle par Grad-CAM sur MobileNetV2

### 8.1 Couche Cible : `out_relu` ($7 \times 7 \times 1280$)
Pour MobileNetV2, la dernière couche d'activation convolutive avant le pooling est `out_relu` :
* Dimensions : $7 \times 7$ pixels avec $1\,280$ canaux de caractéristiques.
* Résolution spatiale plus grossière que le CNN Maison ($7 \times 7$ vs $14 \times 14$), mais encodant une sémantique visuelle beaucoup plus riche grâce aux 1 280 filtres.

### 8.2 Correction Technique de la Saturation du Gradient
Sur la première radiographie de test `PNEUMONIA`, MobileNetV2 prédisait une probabilité $p = 1.000000$ (en float32).  
Avec la fonction Sigmoid standard :
$$\frac{\partial p}{\partial z} = p (1 - p) = 1.0 \times (1.0 - 1.0) = \mathbf{0.0}$$
La carte de chaleur était donc initialement toute bleue (gradient nul).  
**Correction implémentée :** Le calcul du gradient est effectué directement par rapport au **logit linéaire pré-sigmoid** $z$, garantissant une dérivée unitaire $\frac{\partial z}{\partial z} = 1.0$ non saturante.

### 8.3 Observation Clinique des Résultats
* Sur les cas de pneumonie, la carte de chaleur de MobileNetV2 encadre parfaitement la région lobaire inférieure droite et gauche.
* L'activation est remarquablement stable et homogène, démontrant que le modèle s'appuie sur la densité volumétrique du poumon.

---

## 9. Analyse Comparative : Transfer Learning vs CNN Fait Maison

| Dimension d'Analyse | Modèle 1 : CNN Fait Maison | Modèle 2 : MobileNetV2 (TL) | Gagnant / Enseignement |
| :--- | :--- | :--- | :---: |
| **Performances Test** | **Acc : 84,13 %** — **F1 : 88,71 %** — **AUC : 0,9596** | Acc : 83,01 % — F1 : 87,95 % — AUC : 0,9577 | 🏆 **CNN Fait Maison** (Meilleur sur les 5 scores) |
| **Sécurité Clinique (FN)** | **1 seul Faux Négatif** (Rappel : 99,74 %) | 3 Faux Négatifs (Rappel : 99,23 %) | 🏆 **CNN Fait Maison** (Moins de patients manqués) |
| **Stabilité d'Apprentissage** | Fortes oscillations initiales (val_loss jusqu'à 5,4) | **Parfaitement stable** dès l'époque 1 (val_loss $\in [0,07 ; 0,25]$) | 🏆 **MobileNetV2** (Convergence ultra-robuste) |
| **Vitesse de Convergence** | Requiert 15 époques complètes | **Prêt dès l'époque 1** (Val Acc > 94 %) | 🏆 **MobileNetV2** (Idéal si temps d'entraînement critique) |
| **Taille & Empreinte** | **423 361 param.** (`5,0 Mo`) | 2 427 201 param. (`23 Mo`) | 🏆 **CNN Fait Maison** (5,7× plus compact) |
| **Précision Grad-CAM** | Résolution $14 \times 14$ (bonne localisation) | Résolution $7 \times 7$ (zones plus larges) | 🏆 **CNN Fait Maison** (Contours plus détaillés) |

---

## 10. Synthèse & Cas d'Usage Recommandés

### Quand choisir MobileNetV2 ?
1. **Données extrêmement limitées ($< 500$ images) :** Lorsque l'on ne dispose pas d'assez de données pour entraîner un CNN from scratch sans surapprentissage sévère.
2. **Entraînement rapide sous contrainte de temps :** La Phase 1 fournit un modèle exploitable à $> 94 \%$ d'accuracy en quelques minutes seulement.
3. **Environnements industriels standards :** Le Transfer Learning offre une garantie de robustesse contre les artefacts atypiques.

### Bilan Final du Projet
Dans notre étude comparative sur 5 856 radiographies, bien que MobileNetV2 confirme sa réputation d'extrême stabilité et de rapidité de convergence, le **CNN Fait Maison est le modèle retenu** pour sa compacité supérieure et son niveau de rappel inégalé ($99,74 \%$ avec un unique faux négatif).
