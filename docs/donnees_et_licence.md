# Jeu de données MVTec AD 2

La catégorie Sheet Metal provient du site officiel MVTec AD 2 : https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2/downloads . Elle comprend les dossiers train, validation, test_public, test_private et test_private_mixed. Seul test_public fournit des masques utilisables localement pour les anomalies.

Les données MVTec AD 2 sont distribuées sous licence CC BY-NC-SA 4.0, pour usage non commercial et avec attribution. Le projet est indépendant de MVTec et de Safran.AI. Le dépôt GitHub doit ignorer data/ et artifacts/ ; donner le lien officiel pour télécharger le jeu de données.

L'article de référence : Lars Heckler-Kram et al., The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised Anomaly Detection, International Journal of Computer Vision, 2026.

Version portable dérivée : images de train, validation et test_public redimensionnées à 256 × 256 pixels puis réencodées en JPEG qualité 95, masques réencodés en PNG avec interpolation nearest. Toutes les images et masques du test public sont présents. Les partitions privées sont exclues. Les métriques calculées sur cette version dérivée ne sont pas des scores officiels haute résolution.
