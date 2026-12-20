# AeroSentinel-DRL

Drone autonome de patrouille urbaine en simulation, basé sur une navigation hybride et le Deep Reinforcement Learning (DRL). Le projet combine une planification globale des rues, une gestion énergétique de la mission et une politique de contrôle local apprise avec PPO, Recurrent PPO ou SAC.

Le développement concerne actuellement la navigation, l'évitement d'obstacles, la couverture des rues et le retour aux stations de recharge. L'intégration de la vision par ordinateur, de la reconnaissance d'actions et de la détection d'incidents est prévue lors d'une phase ultérieure.

## Architecture du projet

![Architecture fonctionnelle d'AeroSentinel-DRL](assets/architecture.png)

1. Le générateur procédural crée une ville, une carte de hauteurs 2.5D, un masque des rues, les géométries des bâtiments et un graphe NetworkX pondéré.
2. Le Chinese Postman Problem calcule un circuit fermé couvrant toutes les rues du graphe de mission. Dijkstra calcule le chemin navigable le plus court vers une station accessible.
3. Le gestionnaire de mission sélectionne le waypoint actif, surveille la batterie, déclenche le retour à la recharge et conserve l'avancement de la patrouille.
4. L'environnement Gymnasium fournit au réseau une observation normalisée de 110 valeurs et calcule la récompense.
5. La politique PPO, Recurrent PPO ou SAC produit quatre corrections continues. La commande hybride les combine avec une vitesse de référence vers le waypoint, puis applique les limites physiques.
6. Le contrôleur de vol applique les commandes dans PyBullet. Le nouvel état du drone, les distances LiDAR et les événements de mission alimentent l'observation suivante.

Le mode DIRECT permet l'entraînement sans interface graphique. Le mode GUI permet de visualiser les déplacements du drone.

## Résultats et état du développement

### Essais du 20 décembre 2026

**Évitement sans freinage automatique.** Sur 40 parcours en trafic normal avec deux mobiles et un obstacle fixe, le PPO local V2 termine **33 missions sur 40 (82,5 %)** avec sept blocages et aucune collision. Le PPO local V1 en termine 15, le LSTM réentraîné 3 et le suivi de waypoints seul 3. Sur un autre lot avec un seul mobile lent, la V2 termine 20/20 missions. Elle termine aussi 20/20 parcours avec un petit obstacle fixe et 16/20 en trafic normal avec bruit LiDAR. Les 11 échecs des quatre lots sont des blocages. Aucun freinage automatique ni aucune collision n’ont été enregistrés sur ces 100 missions.

**Patrouille complète en simulation.** Le PPO local V2 termine **12 circuits sur 12** sans freinage automatique. Chaque circuit atteint 100 % de couverture avec deux entrées en recharge, soit 24 au total. Les 12 villes sont un échantillon limité, avec sept obstacles supplémentaires sur toute la ville contre trois sur un seul îlot en trafic normal. Le PPO Motion avec freinage directionnel termine 9 circuits sur 12 (75 %) sur les cartes 920000 à 920011. Sa couverture moyenne des rues atteint 85 %. Il subit deux collisions et un blocage. Les journaux comptent 20 entrées en recharge, dont 18 au cours des neuf missions réussies. Sur les mêmes villes, le PPO Motion sans freinage et les waypoints avec freinage sans correction du réseau ne terminent aucun circuit.

Pour la démonstration courte, rejouer la graine 995000. Le PPO local V2 termine le circuit en 848 commandes sans freinage automatique. La seconde commande rejoue le même réseau sur la ville 920000 avec deux recharges. Le dossier de livraison fournit les poids et leurs configurations.

```powershell
python -m evaluation.evaluate models/ppo/ppo_local_v2/checkpoints/stage_06_eval_000008192.zip --stage 8 --seed 995000 --steps 1800 --show --output results/demo_v2
python -m evaluation.evaluate models/ppo/ppo_local_v2/checkpoints/stage_06_eval_000008192.zip --stage 10 --scenario-run models/ppo/ppo_motion_v1 --seed 920000 --steps 60000 --show --output results/demo_ville_v2
```

Les nouvelles expériences sont configurées dans `configs/lstm_repair.yaml`, `configs/ppo_local.yaml`, `configs/ppo_local_v2.yaml` et `configs/rewards_repair.yaml`. Le modèle récurrent garde un acteur préentraîné et repart avec un critique séparé. Les PPO locaux utilisent une recherche de paramètres sur des rencontres courtes, puis une mise à jour avec PPO. Le réseau reçoit une observation de taille 110 et en extrait quatre mesures de proximité LiDAR. Les commandes à appliquer sont apprises. Le mode `monitor` utilise le risque pour la récompense et conserve les commandes de vol sans freinage automatique.

### Expérience historique à six phases

Expérience PPO de référence sur CUDA, le 19 décembre 2026. Les checkpoints sont évalués de manière déterministe dans PyBullet. Une réussite signifie que le circuit de patrouille de la phase a été terminé sans collision ni autre échec terminal.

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

Une nouvelle expérience d'affinage PPO utilise les poids du checkpoint validé de la phase 4, un freinage directionnel basé sur quatre scans LiDAR et une pénalité des demandes de vitesse dangereuses. La phase 5 est subdivisée en cinq tâches (obstacles statiques variés, un obstacle mobile lent, plusieurs obstacles mobiles lents, vitesse normale, puis bruit LiDAR). Chaque tâche possède son propre seuil de réussite. Les résultats ci-dessus correspondent à l'expérience de référence.

Avec le freinage actif, le PPO a franchi les étapes lentes. À vitesse normale, le meilleur score a été de 13/20 et le dernier de 9/20. Sur les 16 évaluations de cette étape, 173 épisodes sur 320 se sont terminés par une collision avec un obstacle mobile. Les mêmes scénarios ont été rejoués à chaque évaluation. Les performances du modèle récurrent restent à établir.

## Installation

Utiliser Python 3.11. Sous Windows, une installation de PyBullet via Conda/Miniforge permet d'utiliser un paquet précompilé lorsque la distribution pip n'est pas disponible.

```bash
conda create -n aerosentinel -c conda-forge python=3.11 pybullet -y
conda activate aerosentinel
python -m pip install -r requirements.txt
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

Les tests portent notamment sur la mémoire récurrente, le mode de surveillance, la géométrie, la connexité du graphe, la couverture, la dynamique du drone, le LiDAR, la recharge, les récompenses, le curriculum et la compatibilité Gymnasium avec les vérificateurs d'environnement.

### Recurrent PPO avec LSTM

Le fichier `configs/recurrent_ppo.yaml` définit la politique `MlpLstmPolicy` de SB3-Contrib. À chaque décision (0,1 s), les 110 observations alimentent deux LSTM distincts de 128 unités chacun. Chaque LSTM est suivi de deux couches de 128 et 64 unités. L’acteur produit quatre corrections continues et le critique estime la valeur de l’état. La mémoire est conservée entre les décisions et réinitialisée au début de chaque épisode, y compris pendant la visualisation.

Le mode `avoidance_mode: monitor` enregistre les commandes à risque (`risky_commands`) et le temps estimé avant contact. Les commandes et la récompense restent indépendantes de cette estimation. Les pénalités de proximité et de collision restent actives. Le guidage vers le waypoint, les limites de vol et la gestion de la recharge restent déterministes. Le mode `active` conserve le freinage classique et sa pénalité de vitesse. Le mode `disabled` désactive le calcul du risque.

La nouvelle expérience démarre à la première étape avec des poids neufs. Les périodes intermédiaires de 9 et 7,5 s précèdent la période de 6 s des obstacles mobiles. Les étapes 10, 11 et 12 correspondent donc à la vitesse normale, au bruit LiDAR, puis à la patrouille avec recharge. Chaque expérience sauvegarde son curriculum et ses paramètres. Pour isoler l'effet de la mémoire, comparer les politiques avec le même mode d'évitement, les mêmes scénarios et les mêmes budgets.

| Paramètre | Valeur initiale |
| --- | ---: |
| Budget maximal sur 12 étapes | 1 048 576 actions |
| Actions par collecte | 1 024 |
| Taille de lot | 128 |
| Époques par collecte | 5 au maximum |
| Taux d’apprentissage | 0,0002 |
| Gamma / GAE lambda | 0,995 / 0,95 |
| Clip / KL cible | 0,2 / 0,02 |
| Évaluation | Tous les 8 192 pas, 20 épisodes |
| Passage à l’étape suivante | Au moins 16/20 deux fois de suite |

Le test court vérifie l’intégration, avec des épisodes limités à 12 actions. La seconde commande lance l’expérience complète.

```bash
python -m agents.train_recurrent_ppo --smoke --device cuda
python -m agents.train_recurrent_ppo --device cuda --run-name lstm_city
```

Les checkpoints de Recurrent PPO sont compatibles avec les commandes de reprise et de visualisation suivantes.

```bash
python -m agents.train_recurrent_ppo --resume models/recurrent_ppo/lstm_city/checkpoints/stage_01_eval_000008192.zip
python -m evaluation.evaluate models/recurrent_ppo/lstm_city/checkpoints/stage_01_eval_000008192.zip --show --free-camera --until-terminal
tensorboard --logdir logs/recurrent_ppo
```

### Généralisation sur des scénarios variés

Le fichier `configs/lstm_generalization_v2.yaml` active dix étapes définies dans `configs/curriculum_v2.yaml`. Le départ, le lacet initial, les largeurs de rue et les dimensions et positions des obstacles varient selon la graine. Les obstacles restent entre les zones d'arrivée des waypoints. La vitesse de référence passe progressivement de 1,4 à 2,2 m/s. Chaque épisode d'entraînement à partir de l'étape 2 a 85 % de chances de correspondre à l'étape courante. Les autres épisodes révisent les étapes précédentes.

La validation varie les graines entre les évaluations et répartit le premier obstacle entre cinq décalages latéraux. Les étapes avec obstacles conservent leurs obstacles en validation. Après deux scores consécutifs d'au moins 16/20, une vérification supplémentaire exige 4/5 sur chaque étape précédente et sur une rue dégagée. Un échec réinitialise la série. Les graines et les résultats sont enregistrés dans `curriculum_progress.yaml`. Une étape qui épuise son budget arrête l'expérience.

Depuis la racine du projet, dans PowerShell, utiliser un nom de dossier inédit pour chaque expérience.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest discover -s tests -v
& $py -m agents.train_recurrent_ppo --config configs/lstm_generalization_v2.yaml --smoke --device cuda
& $py -m agents.train_recurrent_ppo --config configs/lstm_generalization_v2.yaml --device cuda --run-name lstm_generalization_v2
```

Pour les comparaisons, ajouter soit `--rewards configs/rewards_v2.yaml` pour les nouvelles récompenses, soit `--encoder configs/lidar_encoder.yaml` pour séparer les 98 distances LiDAR des 12 autres entrées avant les LSTM. La configuration de base utilise les récompenses d'origine et les 110 observations sans encodeur supplémentaire.

### PPO avec estimation du mouvement par LiDAR

La configuration `configs/ppo_motion.yaml` reprend la politique PPO classique à la vitesse normale des obstacles. Elle conserve le freinage directionnel actif de cette expérience. Les 110 entrées initiales sont suivies de 96 valeurs. Chaque faisceau horizontal reçoit deux composantes de vitesse et la dispersion des positions observées, normalisées. Les actions restent au nombre de quatre.

Le module `environment/lidar_motion.py` regroupe les impacts voisins, les projette dans le repère du monde avec la position et le lacet du drone, puis associe les groupes proches entre les scans. Il ajuste la vitesse sur 4 à 7 scans et l'exprime dans le repère du drone. Une piste absente ou trop courte fournit des zéros. Les observations ne contiennent ni identifiant PyBullet ni vitesse réelle d'un obstacle. Les occultations et les changements de rayon peuvent produire des estimations erronées, surtout à distance. Les poids supplémentaires de l'acteur et du critique commencent à zéro lors du transfert de la politique d'origine.

```powershell
$source = "models/ppo/ppo_avoidance_cuda_20261219_223016/checkpoints/stage_08_eval_000163840.zip"
& $py -m agents.train_ppo --config configs/ppo_motion.yaml --init-from $source --start-stage 8 --device cuda --run-name ppo_motion_v1
```

La commande suppose que le checkpoint source est disponible localement. Une reprise utilise uniquement `--resume` avec un checkpoint de la nouvelle expérience. Les paramètres sont relus depuis son dossier.

### Tests sur des graines indépendantes

Pour comparer deux modèles sur les mêmes scénarios, indiquer le numéro de la tâche dans leur curriculum commun. L'option `--mask-motion` ajoute une évaluation qui masque uniquement les 96 entrées supplémentaires. Les fichiers CSV contiennent une ligne par épisode, et `summary.json` regroupe les résultats.

```powershell
$checkpoint = "models/ppo/ppo_motion_v1/checkpoints/stage_08_eval_000008192.zip"
& $py -m evaluation.compare_models $source $checkpoint --stage 8 --episodes 20 --seed 900000 --mask-motion --output results/comparaison_ppo
& $py -m evaluation.evaluate $checkpoint --stage 8 --seed 900000 --show --free-camera --until-terminal
```

### Comparaison des deux politiques LSTM

La commande suivante lance les expériences définies dans `configs/experiment_queue.yaml`. Elle nécessite les modèles locaux PPO Motion et LSTM indiqués dans ce fichier. Choisir des noms et un répertoire de résultats inutilisés pour chaque nouvelle série.

```powershell
& $py -m agents.experiment_queue --config configs/experiment_queue.yaml
```

Avec `parallel_training: true`, le programme lance les deux LSTM sur CUDA en parallèle du PPO déjà en cours. Avec `false`, il attend la fin de PPO puis lance les deux LSTM successivement. Les deux repartent des mêmes poids à l’étape 2 avec un nouvel optimiseur. Le second ajoute une branche de 64 sorties pour les 96 mesures de mouvement. Les poids qui relient cette branche aux deux LSTM commencent à zéro. Le contrôleur de suivi des waypoints reste actif. Pendant l’entraînement, le dispositif de freinage mesure les risques sans modifier la commande.

Les budgets et le mélange des étapes sont dans `configs/lstm_extended.yaml`. Chaque évaluation porte sur 20 épisodes, toutes les 16 384 actions. La promotion exige au moins 80 % deux fois de suite et la réussite des contrôles sur les tâches précédentes.

Un processus CPU évalue le meilleur checkpoint de l’étape la plus avancée de chaque modèle sur les mêmes scénarios PPO. Les tests de l’étape 8 comparent les entrées de mouvement actives et masquées quand elles existent. Ceux de l’étape 10 comparent le freinage actif et le mode observation. Chaque condition utilise 100 épisodes. Si un modèle reste bloqué avant ces étapes, le test mesure sa capacité à réaliser une tâche qu’il n’a pas encore apprise.

Le fichier `results/lstm_comparison_v3/comparison.csv` regroupe les résultats par modèle et condition. Chaque sous-dossier contient les épisodes en CSV et un bilan `summary.json`. En mode parallèle, les autres entraînements continuent si un modèle rencontre une erreur.

### Patrouille avec altitude libre et obstacles mobiles

`configs/experiment_3d.yaml` lance les deux variantes LSTM à partir du même checkpoint, avec les mesures de mouvement puis sans elles. Les deux utilisent `configs/lstm_3d.yaml` et les neuf étapes de `configs/curriculum_3d.yaml`.

```powershell
& $py -m agents.experiment_queue --config configs/experiment_3d.yaml
```

En patrouille, la politique commande seule la vitesse verticale. Les limites de vol sont de 2 à 8 m. Le franchissement des waypoints se mesure dans le plan horizontal. Le calcul de la progression, la dépense énergétique, le trajet de recharge et la reprise restent en 3D. Le freinage automatique est désactivé.

Les obstacles suivent des trajectoires transversales, longitudinales, diagonales, verticales ou en huit. Sur le premier tronçon, les phases des déplacements longitudinaux simulent un passage dans le même sens ou en sens inverse à la vitesse de référence. La période varie selon l’obstacle. Dès la première étape, 25 % des épisodes d’entraînement en moyenne incluent des trajectoires mobiles. La validation de chaque étape conserve sa tâche propre.

Les tests indépendants des étapes 7 et 9 utilisent chacun 100 scénarios par modèle et commencent après les deux entraînements. Leurs résultats sont regroupés dans `results/flight_3d_v1/comparison.csv`.

### Adaptation directe du LSTM aux obstacles mobiles

`configs/experiment_moving.yaml` reprend les poids du LSTM à 110 entrées qui a réussi 17 missions sur 20 à l’étape des petits obstacles fixes. L’entraînement démarre à l’étape 6 du même curriculum, sur des obstacles mobiles lents, avec un nouvel optimiseur et un taux d’apprentissage de 0,00003. Les étapes 3 à 5 sont sautées et restent non validées.

```powershell
& $py -m agents.experiment_queue --config configs/experiment_moving.yaml
```

Le tirage réserve 80 % des épisodes à la tâche courante. À l’étape 6, les 20 % restants se répartissent entre tâches statiques et navigation. Le freinage automatique reste désactivé. Une évaluation à 16 réussites sur 20 suffit si les contrôles de rétention réussissent également. Ces contrôles portent sur la navigation, les petits obstacles fixes, un trajet dégagé et les étapes validées depuis le début de cette adaptation.

Les tests finaux utilisent 100 épisodes par condition sur des graines réservées aux obstacles mobiles lents, aux obstacles à vitesse normale et aux petits obstacles fixes. Le bilan est enregistré dans `results/lstm_moving_v1/comparison.csv`.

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

Pour initialiser une nouvelle expérience PPO avec les poids du checkpoint de la phase 4 et les nouvelles configurations, utiliser :

```bash
python -m agents.train_ppo --device cuda --run-name ppo_avoidance --init-from models/ppo/ppo_residual_cuda_20261219_143554/checkpoints/stage_04_end_000081920.zip --start-stage 5
```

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

Par défaut, l'espace d'observation est une boîte Gymnasium de forme `(110,)`, de type `float32`, normalisée dans `[-1, 1]`.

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

Le contrôleur directionnel (`environment/avoidance.py`) utilise quatre scans LiDAR alignés dans le repère du monde pour estimer la vitesse de rapprochement et le temps avant contact. En mode actif, il limite la vitesse dans le couloir de déplacement et réduit la commande de référence vers un waypoint bloqué avant d'appliquer la correction de la politique. L'espace d'observation du réseau conserve 110 valeurs et l'espace d'action quatre valeurs.

### Contrôle de vol

`Drone(client_id, position)` ajoute un corps dynamique à un monde PyBullet. La méthode `apply_velocity_control(vx, vy, vz, yaw_rate)` est appelée avant chaque pas physique. Les trois vitesses physiques sont exprimées en m/s dans les axes du monde, et le taux de lacet en rad/s autour de l'axe vertical +Z.

Le modèle utilise une sphère de collision et un volume rectangulaire pour la visualisation. Le contrôleur applique une force proportionnelle à l'erreur de vitesse et compense la gravité. Un couple stabilise le roulis et le tangage, et suit la consigne de lacet. Les accélérations sont bornées. La propulsion est modélisée par des forces et couples globaux. La simulation s'effectue à 240 Hz, avec une décision de la politique toutes les 0,1 seconde (24 pas physiques). Les gains et limites sont configurés dans `configs/drone.yaml`.

### LiDAR 3D

`Lidar3D(drone).scan()` retourne 98 distances en mètres de type NumPy `float32`, mesurées depuis le centre du drone jusqu'à la première surface rencontrée, ou jusqu'à la portée configurée de 30 m en espace libre. Le groupe de collision du drone est filtré. Les directions suivent le lacet et compensent le roulis et le tangage. Les deux dernières étapes du curriculum ajoutent un bruit gaussien aux mesures.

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

La batterie a une capacité nominale de 25 Wh et une consommation de 0,025 Wh/m, soit une autonomie théorique de 1 000 m. Une réserve de 3 Wh est conservée pour la sécurité. Les phases de navigation et d'évitement utilisent une capacité augmentée pour apprendre les tâches de navigation, et la dernière utilise les paramètres réels du modèle de batterie simulé.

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
| Proximité d'un obstacle (seuil 3 m) | Jusqu'à −10 par seconde |
| Demande de vitesse dangereuse | Jusqu'à −20 par seconde |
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
| Timesteps maximum (curriculum complet) | 884 736 |
| Timesteps maximum (affinage depuis la phase 5) | 638 976 |
| N_steps | 1 024 |
| Batch size | 128 |
| Nombre d'epochs par mise à jour | 5 |
| Learning rate | 0,0001 |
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
├── agents/                   # Entraînement PPO, Recurrent PPO et SAC, curriculum, checkpoints
├── configs/                  # Paramètres YAML de la ville, du drone et du DRL
├── environment/              # Ville, PyBullet, drone, LiDAR, évitement, batterie, Gymnasium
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
