# Protocole expérimental Sheet Metal

Les images normales de train/good alimentent la mémoire de patches. Les images normales de validation/good déterminent un seuil exploratoire égal au 95e percentile des scores de validation. Ces images ne sont pas incluses dans l'entraînement.

Les images du test_public/good et du test_public/bad servent à calculer AUROC et average precision image. Les masques de test_public/ground_truth/bad servent à l'AUROC pixel avec sous-échantillonnage uniforme. Le score image est le maximum des distances de patch à la mémoire normale. Il n'est pas une probabilité.

Les images test_private et test_private_mixed n'ont pas de vérité terrain publique. Leur évaluation officielle exige le serveur MVTec ; aucun score privé local ne doit être annoncé.

Limites : caractéristiques ImageNet figées, résolution redimensionnée à 256 pixels, localisation interpolée depuis 16 par 16 patches, sensibilité aux éclairages et aux petites anomalies. Pour progresser : comparer PatchCore et une baseline simple, faire des ablations sur résolution et taille de mémoire, répéter sur plusieurs graines, mesurer la robustesse aux changements d'éclairage et documenter temps mémoire et latence.
