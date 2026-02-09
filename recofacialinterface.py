import customtkinter as ctk
import tkinter as tk
from tkinter import messagebox
import cv2
import face_recognition
import os
from PIL import Image, ImageTk

class FaceRecognitionApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Reconnaissance Faciale en Temps Réel")
        self.geometry("800x600")
        self.resizable(False, False)

        # Configurer le layout de la grille (1 colonne, 2 lignes)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1) # Pour la vidéo
        self.grid_rowconfigure(1, weight=0) # Pour les contrôles

        # --- Variables ---
        self.video_capture = None
        self.is_running = False
        self.known_face_encodings = []
        self.known_face_names = []
        self.process_this_frame = True # Pour optimiser la détection
        self.last_detected_name = "Inconnu"

        # --- Chargement des visages connus ---
        self.load_known_faces("faces_connues") # Dossier où sont stockés les visages connus

        # --- Composants de l'interface ---
        # Frame pour la vidéo
        self.video_frame = ctk.CTkFrame(self)
        self.video_frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        self.video_frame.grid_columnconfigure(0, weight=1)
        self.video_frame.grid_rowconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(self.video_frame, text="")
        self.video_label.grid(row=0, column=0, sticky="nsew")

        # Frame pour les contrôles
        self.control_frame = ctk.CTkFrame(self)
        self.control_frame.grid(row=1, column=0, padx=10, pady=10, sticky="ew")
        self.control_frame.grid_columnconfigure((0, 1, 2), weight=1)

        self.start_button = ctk.CTkButton(self.control_frame, text="Démarrer la Caméra", command=self.start_recognition)
        self.start_button.grid(row=0, column=0, padx=5, pady=5)

        self.stop_button = ctk.CTkButton(self.control_frame, text="Arrêter la Caméra", command=self.stop_recognition, state="disabled")
        self.stop_button.grid(row=0, column=1, padx=5, pady=5)

        self.status_label = ctk.CTkLabel(self.control_frame, text="Statut: Prêt", font=ctk.CTkFont(size=16, weight="bold"))
        self.status_label.grid(row=0, column=2, padx=5, pady=5)

        # Ajouter un bouton pour enregistrer un visage
        self.register_face_button = ctk.CTkButton(self.control_frame, text="Enregistrer Visage", command=self.open_register_window)
        self.register_face_button.grid(row=1, column=0, columnspan=3, padx=5, pady=5)
        
        self.face_locations = [] # Garder en mémoire
        self.face_encodings = []
        self.face_names = []
        self.frame_count = 0


    def load_known_faces(self, directory):
        """Charge les encodings des visages connus depuis un dossier."""
        if not os.path.exists(directory):
            os.makedirs(directory)
            messagebox.showinfo("Dossier créé", f"Le dossier '{directory}' a été créé. Placez-y les photos de vos visages connus.")
            return

        for filename in os.listdir(directory):
            if filename.endswith((".jpg", ".png", ".jpeg")):
                path = os.path.join(directory, filename)
                try:
                    image = face_recognition.load_image_file(path)
                    # Assurez-vous qu'il y a au moins un visage dans l'image
                    encodings = face_recognition.face_encodings(image)
                    if encodings:
                        face_encoding = encodings[0]
                        self.known_face_encodings.append(face_encoding)
                        self.known_face_names.append(os.path.splitext(filename)[0]) # Nom sans extension
                        print(f"Chargé: {os.path.splitext(filename)[0]}")
                    else:
                        print(f"Aucun visage trouvé dans {filename}, ignoré.")
                except Exception as e:
                    print(f"Erreur lors du chargement de {filename}: {e}")
        messagebox.showinfo("Chargement terminé", f"{len(self.known_face_names)} visages connus chargés.")

    
    
    def update_frame(self):
        if self.is_running and self.video_capture.isOpened():
            ret, frame = self.video_capture.read()
            if ret:
                # 1. On traite 1 frame sur 4 pour soulager le CPU
                if self.frame_count % 4 == 0:
                    # Redimensionner (fx=0.25) est parfait pour la vitesse
                    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                    
                    # Détection
                    self.face_locations = face_recognition.face_locations(rgb_small_frame)
                    self.face_encodings = face_recognition.face_encodings(rgb_small_frame, self.face_locations)

                    self.face_names = []
                    for face_encoding in self.face_encodings:
                        matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding)
                        name = "Inconnu"

                        if True in matches:
                            first_match_index = matches.index(True)
                            name = self.known_face_names[first_match_index]
                        
                        self.face_names.append(name)
                        self.last_detected_name = name

                self.frame_count += 1

                # 2. Dessiner les résultats (on utilise les dernières positions connues)
                for (top, right, bottom, left), name in zip(self.face_locations, self.face_names):
                    top *= 4
                    right *= 4
                    bottom *= 4
                    left *= 4

                    color = (0, 255, 0) if name != "Inconnu" else (0, 0, 255)
                    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                    cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
                    cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)
                
                self.status_label.configure(text=f"Détection: {self.last_detected_name}")

                # 3. Conversion et affichage
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                imgtk = ImageTk.PhotoImage(image=img)
                self.video_label.imgtk = imgtk 
                self.video_label.configure(image=imgtk)

            # Rappel de la fonction (10ms est un bon compromis)
            self.after(10, self.update_frame)

    def start_recognition(self):
        """Démarre la capture vidéo et la reconnaissance."""
        if not self.is_running:
            self.video_capture = cv2.VideoCapture(0) # 0 pour la webcam par défaut
            if not self.video_capture.isOpened():
                messagebox.showerror("Erreur Caméra", "Impossible d'ouvrir la caméra. Vérifiez qu'elle n'est pas déjà utilisée.")
                return

            self.is_running = True
            self.start_button.configure(state="disabled")
            self.stop_button.configure(state="normal")
            self.update_frame()
            self.status_label.configure(text="Statut: Caméra démarrée")

    def stop_recognition(self):
        """Arrête la capture vidéo et la reconnaissance."""
        if self.is_running:
            self.is_running = False
            if self.video_capture:
                self.video_capture.release() # Libérer la caméra
            self.start_button.configure(state="normal")
            self.stop_button.configure(state="disabled")
            self.video_label.configure(image=None) # Effacer l'image
            self.status_label.configure(text="Statut: Arrêtée")
            self.last_detected_name = "Inconnu"


    def open_register_window(self):
        """Ouvre une nouvelle fenêtre pour enregistrer un nouveau visage."""
        if not self.video_capture or not self.video_capture.isOpened():
            messagebox.showwarning("Caméra requise", "Veuillez démarrer la caméra avant d'enregistrer un visage.")
            return

        register_window = ctk.CTkToplevel(self)
        register_window.title("Enregistrer un nouveau visage")
        register_window.geometry("400x300")
        register_window.transient(self) # Fenêtre enfant

        register_window.grid_columnconfigure(0, weight=1)
        for i in range(4): register_window.grid_rowconfigure(i, weight=1)

        ctk.CTkLabel(register_window, text="Nom du visage à enregistrer:").grid(row=0, column=0, padx=10, pady=10)
        
        name_entry = ctk.CTkEntry(register_window, placeholder_text="Ex: John Doe")
        name_entry.grid(row=1, column=0, padx=10, pady=5, sticky="ew")

        ctk.CTkButton(register_window, text="Prendre Photo et Enregistrer", command=lambda: self.save_current_face(name_entry.get(), register_window)).grid(row=2, column=0, padx=10, pady=10)
        ctk.CTkButton(register_window, text="Annuler", command=register_window.destroy).grid(row=3, column=0, padx=10, pady=5)

    def save_current_face(self, name, window):
        """Capture le visage actuel et l'enregistre."""
        if not name.strip():
            messagebox.showwarning("Nom manquant", "Veuillez entrer un nom pour le visage.")
            return

        ret, frame = self.video_capture.read()
        if not ret:
            messagebox.showerror("Erreur Caméra", "Impossible de prendre une photo.")
            return

        # Trouver tous les visages dans le frame
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)

        if not face_locations:
            messagebox.showwarning("Aucun visage", "Aucun visage détecté dans l'image. Veuillez vous placer devant la caméra.")
            return
        elif len(face_locations) > 1:
            messagebox.showwarning("Trop de visages", "Plusieurs visages détectés. Assurez-vous d'être seul devant la caméra.")
            return
        
        # Un seul visage détecté, l'enregistrer
        top, right, bottom, left = face_locations[0]
        # Extraire le visage de l'image
        face_image = frame[top:bottom, left:right]

        save_dir = "faces_connues"
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        filepath = os.path.join(save_dir, f"{name}.jpg")
        cv2.imwrite(filepath, face_image)

        # Recharger tous les visages pour inclure le nouveau
        self.known_face_encodings = []
        self.known_face_names = []
        self.load_known_faces(save_dir)

        messagebox.showinfo("Enregistrement réussi", f"Le visage de '{name}' a été enregistré.")
        window.destroy() # Fermer la fenêtre d'enregistrement

if __name__ == "__main__":
    app = FaceRecognitionApp()
    app.mainloop()