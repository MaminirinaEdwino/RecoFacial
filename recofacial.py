import face_recognition

# 1. Charger une image de référence (votre visage)
image_perso = face_recognition.load_image_file("moi.jpg")
encoding_perso = face_recognition.face_encodings(image_perso)[0]

# 2. Charger l'image à tester (inconnue)
image_test = face_recognition.load_image_file("inconnu.jpg")
encoding_test = face_recognition.face_encodings(image_test)[0]

# 3. Comparer les deux signatures
resultat = face_recognition.compare_faces([encoding_perso], encoding_test)

if resultat[0]:
    print("Accès autorisé : Visage reconnu !")
else:
    print("Accès refusé.")