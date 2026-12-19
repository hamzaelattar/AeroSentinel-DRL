# Drone et LiDAR en simulation

## Contrôle de vol

`Drone(client_id, position)` ajoute un corps dynamique à un monde PyBullet. Appeler `apply_velocity_control(vx, vy, vz, yaw_rate)` avant chaque `stepSimulation()` pendant laquelle la consigne doit être appliquée. Les trois vitesses sont exprimées en m/s dans les axes du monde. Le taux de lacet est exprimé en rad/s autour de l’axe vertical +Z.

Le modèle utilise une sphère de collision et un volume rectangulaire pour la visualisation. Le contrôleur applique au centre du corps une force proportionnelle à l’erreur de vitesse et compense la gravité du monde. Un couple stabilise le roulis et le tangage, et suit la consigne de lacet. Les accélérations de commande sont bornées. La propulsion est modélisée par ces forces et couples globaux. La masse et le rayon ainsi que les gains et limites sont définis dans `configs/drone.yaml`.

## LiDAR 3D

`Lidar3D(drone).scan()` retourne un vecteur NumPy `float32` de 98 distances en mètres depuis le centre du drone. Chaque mesure correspond à la première surface rencontrée, ou à la portée configurée en espace libre. Le groupe de collision réservé au drone est filtré pour le LiDAR. Les mesures sont instantanées et idéales.

L’ordre du vecteur est fixe. Chaque anneau commence à l’azimut du drone et progresse dans le sens antihoraire autour de +Z. Le repère conserve le lacet et compense le roulis et le tangage.

| Indices | Élévation | Rayons |
| --- | --- | --- |
| 0–31 | 0° | 32 |
| 32–47 | +30° | 16 |
| 48–63 | +60° | 16 |
| 64–79 | −30° | 16 |
| 80–95 | −60° | 16 |
| 96 | Vertical vers le haut | 1 |
| 97 | Vertical vers le bas | 1 |

Depuis la racine du projet, ouvrir la scène de démonstration avec `python -m environment.sensors`. Les rayons orange atteignent une surface et les rayons bleus atteignent la portée maximale. Pour afficher les rayons dans un autre monde PyBullet ouvert en mode GUI, appeler `scan(draw=True)`.
