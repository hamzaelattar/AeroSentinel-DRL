# AeroSentinel-DRL · PPO local V2

Le drone parcourt les rues d'une ville simulée, évite des obstacles et revient à une station pour se recharger. Le projet contient un seul modèle entraîné, **PPO local V2**, prêt à voler dans PyBullet.

## Voir le drone

Depuis la racine du projet dans PowerShell, avec l'environnement Python déjà installé, lancer le circuit court de la graine 995000.

```powershell
.\.venv\Scripts\python.exe -m evaluation.evaluate --show
```

Pour voir une ville complète avec deux recharges, lancer la graine 920000.

```powershell
.\.venv\Scripts\python.exe -m evaluation.evaluate --show --stage 10 --scenario-run configs --seed 920000 --until-terminal
```

La touche **F** bascule entre la caméra libre et le suivi. Ajouter `--free-camera` pour démarrer en caméra libre. Sans `--show`, le vol s'exécute en mode DIRECT. Les commandes sont enregistrées dans `results/policy_preview/actions.csv`. L'option `--output` permet de conserver une autre exécution dans un dossier séparé.

## Comprendre le projet dans l'ordre

1. [evaluation/evaluate.py](evaluation/evaluate.py) charge la politique et exécute la boucle de vol. Commencer par `main()` et `preview()`.
2. [environment/drone_env.py](environment/drone_env.py) rassemble les modules. Lire `reset()`, `step()` et `_command()` pour suivre une décision.
3. [environment/city_generator.py](environment/city_generator.py) construit les rues et leur graphe. [environment/simulation.py](environment/simulation.py) crée la scène physique.
4. [planning/patrol_planner.py](planning/patrol_planner.py) calcule le circuit fermé. [planning/waypoint_manager.py](planning/waypoint_manager.py) le transforme en points de passage.
5. [mission/mission_manager.py](mission/mission_manager.py) choisit la cible. [mission/safety_manager.py](mission/safety_manager.py) vérifie que la batterie permet de continuer puis de rejoindre une station par Dijkstra.
6. [environment/sensors.py](environment/sensors.py) mesure 98 distances. [environment/observations.py](environment/observations.py) crée le vecteur de 110 valeurs.
7. [agents/lidar_encoder.py](agents/lidar_encoder.py) extrait les quatre proximités utilisées par le modèle. PPO propose une correction de vitesse sur trois axes et une correction de lacet. [environment/drone.py](environment/drone.py) applique la commande de vol.
8. Pour étudier l'apprentissage, lire [environment/rewards.py](environment/rewards.py), puis [agents/pretrain_local.py](agents/pretrain_local.py) et [agents/training.py](agents/training.py).

```mermaid
flowchart LR
    Carte --> Itinéraire --> Mission
    Mission -->|Cible| Suivi
    Suivi -->|Vitesse de référence| Commande
    LiDAR -->|4 proximités| PPO
    PPO -->|Correction| Commande
    Commande --> PyBullet
    PyBullet --> LiDAR
    PyBullet -->|Position et énergie| Mission
```

## Quel fichier régler ?

| Besoin | Fichier |
|---|---|
| Poids à 8 192 pas PPO après initialisation CEM | [stage_06_eval_000008192.zip](models/ppo/ppo_local_v2/checkpoints/stage_06_eval_000008192.zip) |
| Paramètres exacts du modèle sauvegardé | [models/ppo/ppo_local_v2/config/](models/ppo/ppo_local_v2/config/) |
| Carte et paramètres de vol de base | [city.yaml](configs/city.yaml) et [drone.yaml](configs/drone.yaml) |
| Nouvel entraînement, réseau, limites V2, CPU ou CUDA | [ppo_local_v2.yaml](configs/ppo_local_v2.yaml) |
| Progression et récompenses V2 | [curriculum_v2.yaml](configs/curriculum_v2.yaml) et [rewards_repair.yaml](configs/rewards_repair.yaml) |
| Scénario de ville du rapport | [curriculum.yaml](configs/curriculum.yaml) et [rewards.yaml](configs/rewards.yaml) |

Le modèle sauvegardé lit son propre dossier de configuration. Il est limité à 2 m/s dans le plan et à 1,5 m/s en montée ou descente. En mode `monitor`, le système mesure le risque sans freiner automatiquement. Le gestionnaire de batterie reste actif.

## Reproduire les résultats

Pour la ville standard, utiliser `--scenario-run configs` à la place de l'ancien dossier de scénario indiqué dans le rapport. Le drone conserve les paramètres V2. L'étape 10 de son propre programme fait varier davantage les obstacles.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest discover -s tests
& $py -m evaluation.compare_models --stage 8 --seed 995000 --episodes 40 --output results/ilot
& $py -m evaluation.compare_models --stage 10 --seed 920000 --episodes 12 --scenario-run configs --output results/ville
```

Les résultats de référence sont de 33/40 sur l'îlot à vitesse normale et de 12/12 sur la ville standard. Les deux essais en ville dense se sont terminés par une collision. Le [rapport illustré](output/pdf/Rapport_AeroSentinel.pdf) détaille les conditions et les limites. Le module `evaluation.paired_trials` permet aussi la comparaison avec le suivi seul.

<details>
<summary>Installation sur une autre machine et nouvel entraînement</summary>

Sous Windows avec Conda, installer Python 3.11 et PyBullet puis les dépendances du projet.

```powershell
conda create -n aerosentinel -c conda-forge python=3.11 pybullet -y
conda activate aerosentinel
python -m pip install -r requirements.txt
```

Dans cet environnement, remplacer `.\.venv\Scripts\python.exe` par `python` dans les commandes ci-dessus. L'évaluation utilise le CPU. L'entraînement complet sur GPU demande une installation de PyTorch compatible CUDA.

Pour reproduire les deux étapes d'apprentissage avec de nouveaux dossiers, exécuter les commandes suivantes depuis un environnement actif.

```powershell
python -m agents.pretrain_local --run-name cem_nouveau
python -m agents.train_ppo --init-from models/ppo/cem_nouveau/checkpoints/initial.zip --start-stage 6 --stop-after-stage 6 --run-name ppo_nouveau --device cuda
```

Le préentraînement CEM utilise le CPU. Le second script ajuste les poids avec PPO. Ajouter `--smoke` à chacune des deux commandes pour vérifier rapidement la chaîne. Utiliser des noms de dossiers distincts pour chaque essai.

Pour repartir du modèle livré avec un nouvel optimiseur et un dossier séparé, utiliser `--init-from` avec son fichier ZIP. L'option `--resume` poursuit un entraînement existant et met à jour son dossier.

</details>
