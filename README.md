# AeroSentinel-DRL

Drone autonome de patrouille urbaine en simulation, basé sur une navigation hybride et le Deep Reinforcement Learning (DRL). Le projet combine une planification globale des rues, une gestion énergétique de la mission et une politique de contrôle local apprise avec PPO ou SAC.

Le développement concerne actuellement la navigation, l'évitement d'obstacles, la couverture des rues et le retour aux stations de recharge. L'intégration de la vision par ordinateur, de la reconnaissance d'actions et de la détection d'incidents est prévue lors d'une phase ultérieure.

## Architecture du projet

![Architecture fonctionnelle d'AeroSentinel-DRL](assets/architecture.png)

1. Le générateur procédural crée une ville, une carte de hauteurs 2.5D, un masque des rues, les géométries des bâtiments et un graphe NetworkX pondéré.
2. Le Chinese Postman Problem calcule un circuit fermé couvrant toutes les rues du graphe de mission. Dijkstra calcule le chemin navigable le plus court vers une station accessible.
3. Le gestionnaire de mission sélectionne le waypoint actif, surveille la batterie, déclenche le retour à la recharge et conserve l'avancement de la patrouille.
4. L'environnement Gymnasium fournit au réseau une observation normalisée de 110 valeurs et calcule la récompense.
5. La politique PPO ou SAC produit quatre corrections continues. La commande hybride les combine avec une vitesse de référence vers le waypoint, puis applique les limites physiques.
6. Le contrôleur de vol applique les commandes dans PyBullet. Le nouvel état du drone, les distances LiDAR et les événements de mission alimentent l'observation suivante.

Le mode DIRECT permet l'entraînement sans interface graphique. Le mode GUI permet de visualiser les déplacements du drone.

## Résultats et état du développement

Dernier entraînement PPO sur CUDA, le 19 décembre 2026. Les checkpoints sont évalués de manière déterministe dans PyBullet. Une réussite signifie que le circuit de patrouille de la phase a été terminé sans collision ni autre échec terminal.

| Phase | Tâche | Derniers résultats | État |
| --- | --- | --- | --- |
| 1 | Navigation sans obstacles, segment de 8 m aller-retour | 100 % (20/20, deux évaluations consécutives) | Validée |
| 2 | Évitement d'un obstacle statique sur une rue | 100 % (20/20, deux évaluations consécutives) | Validée |
| 3 | Patrouille d'un bloc de rues régulières, avec bâtiments | 100 % (20/20, deux évaluations consécutives) | Validée |
| 4 | Patrouille d'un bloc dans des villes variées | 100 % (20/20, deux évaluations consécutives) | Validée |
| 5 | Obstacles statiques et dynamiques, bruit LiDAR | Meilleur taux de réussite 35 %, dernier taux 15 % | À améliorer |
| 6 | Patrouille de la ville entière avec recharge | Évaluation du PPO en attente | En attente |

L'entraînement s'est arrêté automatiquement à **180 224 timesteps**, au terme du budget de la phase 5. La dernière évaluation a donné 3 réussites sur 20 épisodes, avec une couverture moyenne de 38,75 %. Le seuil requis est de 80 % de réussite sur deux évaluations consécutives de 20 épisodes. Les évaluations d'une même phase réutilisent un ensemble de graines reproductibles.

Un test live indépendant du checkpoint final avec la graine 2026 a terminé le circuit de la phase 5 en 569 actions, soit environ 56,9 secondes simulées, avec 100 % de couverture du bloc et sans collision. La fiabilité face aux obstacles dynamiques reste à améliorer. La logique de recharge a été testée au niveau de la mission, et sa validation avec une politique apprise sur la ville entière reste à effectuer.

Les scripts PPO et SAC sont disponibles. L'expérience longue ci-dessus concerne PPO.

## Installation

Utiliser Python 3.11. Sous Windows, une installation de PyBullet via Conda/Miniforge permet d'utiliser un paquet précompilé lorsque la distribution pip n'est pas disponible.

```bash
conda create -n aerosentinel -c conda-forge python=3.11 pybullet -y
conda activate aerosentinel
python -m pip install numpy networkx matplotlib pyyaml gymnasium stable-baselines3 tensorboard
```

Une distribution PyTorch compatible CUDA est nécessaire pour utiliser le GPU. Vérifier sa disponibilité dans l'environnement Python actif.

```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Toutes les commandes suivantes sont à exécuter depuis la racine du dépôt.

## Démarrage rapide

### Génération et visualisation de la ville

```bash
python -m environment.city_generator
python -m environment.simulation --mode GUI --seed 42
python -m planning.patrol_planner --seed 42
python -m environment.sensors
```

La carte 2.5D est sauvegardée dans `results/city_map.png` et le circuit de patrouille dans `results/patrol_route.png`.

### Tests

```bash
python -m unittest discover -s tests -v
```

La suite actuelle comprend 57 tests, notamment sur la géométrie, la connexité du graphe, la couverture, la dynamique du drone, le LiDAR, la recharge, les récompenses, le curriculum et la compatibilité Gymnasium avec les vérificateurs d'environnement.

### Entraînement PPO et SAC

Effectuer un test court d'intégration avant une expérience longue.

```bash
python -m agents.train_ppo --smoke --device cuda
python -m agents.train_ppo --device cuda --run-name ppo_experiment
```

SAC est également configurable.

```bash
python -m agents.train_sac --smoke --device cpu
python -m agents.train_sac --device cuda --run-name sac_experiment
```

Le paramètre `--device cpu` force le CPU et `--device cuda` sélectionne CUDA. La politique est calculée avec PyTorch, tandis que PyBullet effectue ses simulations physiques sur le CPU.

Il est possible de reprendre une expérience à partir d'un checkpoint existant avec `--resume`.

```bash
python -m agents.train_ppo --resume models/ppo/ppo_experiment/checkpoints/stage_01_eval_000008192.zip --device cuda
```

Les paramètres et les configurations d'environnement sont sauvegardés avec chaque expérience. Une phase PPO qui épuise son budget sans atteindre le seuil de réussite bloque la progression du curriculum.

### Suivi et visualisation des résultats

```bash
tensorboard --logdir logs/ppo
```

Pour rejouer en 3D le checkpoint utilisé dans le dernier test live, s'il est disponible localement, utiliser la commande suivante.

```bash
python -m evaluation.evaluate models/ppo/ppo_residual_cuda_20261219_143554/checkpoints/stage_05_eval_000180224.zip --show --free-camera --until-terminal --seed 2026 --output results/live_test
```

La touche **F** active ou désactive le suivi de la caméra. L'option `--until-terminal` désactive la limite de durée de l'épisode. Le test s'arrête lors d'une réussite, d'une collision, d'un autre événement terminal ou de la fermeture de la fenêtre.

Pour une évaluation bornée, utiliser `--steps 300` en remplacement de `--until-terminal`. Les commandes de vol, positions, récompenses et états de mission sont enregistrés dans `actions.csv`. Les évaluations bornées produisent également `actions.png`.

## Caractéristiques techniques

### Ville et planification

| Paramètre | Valeur par défaut |
| --- | --- |
| Taille de la ville | 200 × 200 m |
| Résolution de la carte | 1 m par cellule |
| Largeur des rues | 6–15 m |
| Hauteur des bâtiments | 5–30 m |
| Altitude de patrouille | 5 m |
| Espacement maximal des waypoints | 8 m |
| Tolérance d'arrivée | 1 m |

Le seed permet de reproduire la ville et ses rues. Les bâtiments statiques de PyBullet utilisent les mêmes dimensions et positions que la carte 2.5D.

### Observation et action

L'espace d'observation est une boîte Gymnasium de forme `(110,)`, de type `float32`, normalisée dans `[-1, 1]`.

| Composante | Nombre de valeurs |
| --- | ---: |
| Position actuelle | 3 |
| Vitesse actuelle dans le repère du drone | 3 |
| Lacet (yaw) | 1 |
| Position relative du prochain waypoint | 3 |
| LiDAR 3D | 98 |
| Autonomie restante | 1 |
| Distance navigable vers une station accessible | 1 |
| **Total** | **110** |

Le voisinage du waypoint utilise une échelle locale de 10 m. La vitesse et la position relative de la cible sont exprimées dans le repère horizontal du drone, cohérent avec le LiDAR. Une station inaccessible est représentée par la valeur finie −1.

L'espace d'action est une boîte de forme `(4,)`, normalisée dans `[-1, 1]`. En navigation résiduelle, le réseau produit une correction de vitesse dans le repère du drone et une correction de lacet. La commande de référence guide le drone vers le waypoint. La commande résultante est bornée à 3 m/s horizontalement, 1,5 m/s verticalement et 0,8 rad/s en lacet.

### Contrôle de vol

`Drone(client_id, position)` ajoute un corps dynamique à un monde PyBullet. La méthode `apply_velocity_control(vx, vy, vz, yaw_rate)` est appelée avant chaque pas physique. Les trois vitesses physiques sont exprimées en m/s dans les axes du monde, et le taux de lacet en rad/s autour de l'axe vertical +Z.

Le modèle utilise une sphère de collision et un volume rectangulaire pour la visualisation. Le contrôleur applique une force proportionnelle à l'erreur de vitesse et compense la gravité. Un couple stabilise le roulis et le tangage, et suit la consigne de lacet. Les accélérations sont bornées. La propulsion est modélisée par des forces et couples globaux. La simulation s'effectue à 240 Hz, avec une décision de la politique toutes les 0,1 seconde (24 pas physiques). Les gains et limites sont configurés dans `configs/drone.yaml`.

### LiDAR 3D

`Lidar3D(drone).scan()` retourne 98 distances en mètres de type NumPy `float32`, mesurées depuis le centre du drone jusqu'à la première surface rencontrée, ou jusqu'à la portée configurée de 30 m en espace libre. Le groupe de collision du drone est filtré. Les directions suivent le lacet et compensent le roulis et le tangage. À partir de la phase 5, le curriculum ajoute un bruit gaussien aux mesures.

| Indices | Élévation | Rayons |
| --- | --- | ---: |
| 0–31 | 0° | 32 |
| 32–47 | +30° | 16 |
| 48–63 | +60° | 16 |
| 64–79 | −30° | 16 |
| 80–95 | −60° | 16 |
| 96 | Vertical vers le haut | 1 |
| 97 | Vertical vers le bas | 1 |

La démonstration `python -m environment.sensors` affiche les rayons orange qui atteignent une surface et les rayons bleus qui atteignent la portée maximale. La méthode `scan(draw=True)` permet également de visualiser les rayons dans un monde PyBullet ouvert en mode GUI.

### Batterie et gestion de mission

La batterie a une capacité nominale de 25 Wh et une consommation de 0,025 Wh/m, soit une autonomie théorique de 1 000 m. Une réserve de 3 Wh est conservée pour la sécurité. Les cinq premières phases utilisent une capacité augmentée pour apprendre les tâches de navigation, et la sixième utilise les paramètres réels du modèle de batterie simulé.

Le gestionnaire de mission évalue l'énergie nécessaire pour atteindre le prochain waypoint et revenir à une station accessible. Il pilote les états suivants.

- **PATROL** — suivre les waypoints du circuit.
- **RETURN_TO_CHARGE** — rejoindre une station de recharge.
- **CHARGING** — recharger la batterie à une puissance de 100 W.
- **RESUME_PATROL** — rejoindre le dernier waypoint confirmé et reprendre la couverture.
- **EMERGENCY** — signaler l'impossibilité de poursuivre la mission en sécurité.

### Récompenses

Les coefficients sont configurés dans `configs/rewards.yaml` et restent fixes pendant une expérience.

| Composante | Coefficient |
| --- | ---: |
| Progression vers le waypoint | +4 par mètre |
| Waypoint atteint | +25 |
| Cycle de patrouille terminé | +100 |
| Collision | −150 |
| Proximité d'un obstacle | Jusqu'à −10 par seconde |
| Violation des limites | −50 |
| Temps | −0,3 par seconde |
| Consommation énergétique | −20 par Wh |
| Écart de suivi de vitesse | −0,3 × erreur normalisée au carré |
| Stagnation | −25 |

Les bonus d'un waypoint sont attribués une seule fois par occurrence. La stagnation est détectée après 15 secondes sans progrès suffisant vers le waypoint. Les collisions, l'épuisement de la batterie, la violation des limites, l'état d'urgence, la stagnation et la réussite de la patrouille entraînent une terminaison. Le dépassement de la durée maximale entraîne une troncature.

### Hyperparamètres PPO

| Paramètre | Valeur |
| --- | ---: |
| Politique | MlpPolicy, réseau [128, 128] |
| Timesteps maximum | 524 288 |
| N_steps | 1 024 |
| Batch size | 128 |
| Nombre d'epochs par mise à jour | 5 |
| Learning rate | 0,0002 |
| Gamma | 0,995 |
| GAE lambda | 0,95 |
| Clip range | 0,2 |
| Entropy coefficient | 0,001 |
| Target KL | 0,02 |
| Évaluation | Tous les 8 192 timesteps, 20 épisodes |
| Seed | 42 |

## Organisation du dépôt

```text
AeroSentinel-DRL/
├── agents/                   # Entraînement PPO et SAC, curriculum, checkpoints
├── configs/                  # Paramètres YAML de la ville, du drone et du DRL
├── environment/              # Ville, PyBullet, drone, LiDAR, batterie, Gymnasium
├── planning/                 # Graphe, Chinese Postman, Dijkstra, waypoints
├── mission/                  # Gestion des états, recharge et sécurité
├── evaluation/               # Visualisation et traces des politiques
├── tests/                    # Tests unitaires et d'intégration
├── assets/
│   └── architecture.png      # Schéma de l'architecture
├── models/                   # Checkpoints et configurations sauvegardées
├── logs/                     # TensorBoard, Monitor CSV et évaluations
└── results/                  # Cartes, figures et traces de simulation
```

Les répertoires `models/`, `logs/` et `results/` sont générés localement et exclus du suivi Git par `.gitignore`.
