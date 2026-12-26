"""Loom Train 3.0 • exemples locaux pour Nérial 9B."""
import json
import os
from pathlib import Path
import sys
import threading
import tkinter as tk
from tkinter import messagebox
from queue import Empty, Queue

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "Nerial-1B"))
from atelier_code import CORPUS, PROFILE, fit, publish, select

STUDIO = ROOT.parent / "Lancer-Loom-Studio-9B.cmd"
LEGACY = Path.home() / "Downloads/LoomTrain21/Loom Train.cmd"
BG, PANEL, FG, DIM, ACCENT = "#11121a", "#1b1d29", "#f7f6ff", "#b8b9ce", "#afa1ff"

def train(records):
    profile = fit(records)
    publish(PROFILE, profile)
    return profile

def launch(path):
    if path.exists():
        os.startfile(path)
    else:
        messagebox.showerror("Lancement", f"Fichier absent\n{path}")

def label(parent, title, size=11, color=FG):
    return tk.Label(parent, text=title, bg=BG, fg=color, font=("Segoe UI", size), anchor="w")

def editor(parent, height, font="Cascadia Mono"):
    box = tk.Text(parent, bg=PANEL, fg=FG, insertbackground=FG, font=(font, 11),
                  relief="flat", height=height, width=36, padx=10, pady=8, undo=True, wrap="word")
    return box

def button(parent, title, action, primary=False):
    return tk.Button(parent, text=title, command=action, bg=ACCENT if primary else PANEL,
                     activebackground="#d2caff", fg=BG if primary else FG,
                     font=("Segoe UI", 10, "bold"), padx=12, pady=7, bd=0, cursor="hand2")

class Window:
    def __init__(self, root):
        self.root = root
        root.title("Loom Train 3.0  ·  Nérial 9B")
        root.geometry("1060x800")
        root.minsize(890, 700)
        root.configure(bg=BG, padx=24, pady=18)
        self.records = json.loads(CORPUS.read_bytes())
        self.jobs = Queue()
        header = tk.Frame(root, bg=BG)
        header.pack(fill="x")
        label(header, "Loom Train 3.0", 22).pack(side="left")
        button(header, "Ouvrir Loom Studio", lambda: launch(STUDIO)).pack(side="right")
        if LEGACY.exists():
            button(header, "Salle 2.1 · 29M", lambda: launch(LEGACY)).pack(side="right", padx=8)
        label(root, "Nérial 9B  /  Entraîne la sélection d’exemples de code sur ce PC. Les poids du 9B restent fixes.", 11, DIM).pack(fill="x", pady=(4,16))
        footer = tk.Frame(root, bg=BG)
        footer.pack(side="bottom", fill="x", pady=(12,0))
        self.start = button(footer, "Entraîner et activer", self.begin, True)
        self.start.pack(side="right")
        self.status = label(footer, "", 10, ACCENT)
        self.status.pack(side="left")
        self.status.configure(wraplength=620)
        test = tk.Frame(root, bg=BG)
        test.pack(side="bottom", fill="x", pady=(12,0))
        button(test, "Tester la sélection", self.predict).pack(side="right")
        self.query = tk.Entry(test, bg=PANEL, fg=FG, insertbackground=FG, font=("Segoe UI", 11), bd=0)
        self.query.pack(fill="x", expand=True, side="left", ipady=8, padx=(0,8))
        self.query.insert(0, "Comment lire un fichier en Python ?")
        self.query.bind("<Return>", lambda _: self.predict())
        left = tk.Frame(root, bg=BG)
        left.pack(side="left", fill="y", padx=(0,22))
        label(left, "Fiches d’apprentissage", 12).pack(fill="x", pady=(0,6))
        button(left, "+ Nouvelle fiche", self.new).pack(side="bottom", fill="x", pady=(8,0))
        self.list = tk.Listbox(left, bg=PANEL, fg=FG, font=("Segoe UI", 11), bd=0,
                               selectbackground=ACCENT, selectforeground=BG,
                               width=23, exportselection=False, activestyle="none")
        self.list.pack(fill="y", expand=True)
        for record in self.records:
            self.list.insert("end", record["titre"])
        self.list.bind("<<ListboxSelect>>", self.show)
        right = tk.Frame(root, bg=BG)
        right.pack(fill="both", expand=True)
        label(right, "Langage ou sujet", 12).pack(fill="x", pady=(0,6))
        self.title = tk.Entry(right, bg=PANEL, fg=FG, bd=0, insertbackground=FG, font=("Segoe UI",11))
        self.title.pack(fill="x", ipady=6)
        label(right, "Formulations  ·  une par ligne, au moins deux", 11, DIM).pack(fill="x", pady=(10,4))
        self.requests = editor(right, 4, "Segoe UI")
        self.requests.pack(fill="x")
        label(right, "Exemple de référence", 11, DIM).pack(fill="x", pady=(10,4))
        self.code = editor(right, 7)
        self.code.pack(fill="both", expand=True)
        self.list.selection_set(0)
        self.show()
        self.summary()

    def summary(self):
        count = sum(len(r["demandes"]) for r in self.records)
        active = PROFILE.exists() and json.loads(PROFILE.read_bytes())["fiches"] == self.records
        state = "Profil actif" if active else "À entraîner"
        self.status.config(text=f"{state}   ·   {len(self.records)} fiches   ·   {count} formulations")

    def current(self):
        return {"titre": self.title.get().strip(),
                "demandes": [s.strip() for s in self.requests.get("1.0", "end").splitlines() if s.strip()],
                "exemple": self.code.get("1.0", "end").strip()}

    def discard(self):
        return self.current() == self.original or messagebox.askyesno(
            "Modifications", "Abandonner les modifications de cette fiche ?")

    def show(self, event=None):
        if not self.list.curselection():
            return
        i = self.list.curselection()[0]
        if event and not self.discard():
            self.list.selection_clear(0, "end")
            if self.index is not None:
                self.list.selection_set(self.index)
            return
        self.load(i, self.records[i])

    def new(self):
        if self.discard():
            self.list.selection_clear(0, "end")
            self.load(None, {"titre":"", "demandes":[], "exemple":""})
            self.title.focus_set()

    def load(self, i, record):
        self.index = i
        self.title.delete(0, "end")
        self.title.insert(0, record["titre"])
        for box, value in [(self.requests, "\n".join(record["demandes"])), (self.code, record["exemple"])]:
            box.delete("1.0", "end")
            box.insert("1.0", value)
            box.edit_reset()
        self.original = self.current()

    def predict(self):
        if not PROFILE.exists():
            self.status.config(text="Entraîne d’abord le profil.")
            return
        item = select(json.loads(PROFILE.read_bytes()), self.query.get())
        self.status.config(text="Profil actif   ·   " + (item["titre"] if item else "Aucun exemple assez proche"))

    def begin(self):
        records = self.records.copy()
        idx = self.index if self.index is not None else len(records)
        records[idx:idx+1] = [self.current()]
        self.status.config(text="Entraînement en cours…")
        self.start.configure(state="disabled")
        self.root.protocol("WM_DELETE_WINDOW", lambda: None)
        def work():
            try:
                profile = fit(records)
                publish(CORPUS, records)
                publish(PROFILE, profile)
                self.jobs.put(None)
            except Exception as exc:
                self.jobs.put(str(exc))
        threading.Thread(target=work, daemon=True).start()
        self.root.after(80, self.finish, idx, records)

    def finish(self, idx, records):
        try:
            error = self.jobs.get_nowait()
        except Empty:
            self.root.after(80, self.finish, idx, records)
            return
        self.start.configure(state="normal")
        self.root.protocol("WM_DELETE_WINDOW", self.root.destroy)
        if error:
            self.status.config(text=error)
            return
        self.records = records
        self.list.delete(idx)
        self.list.insert(idx, records[idx]["titre"])
        if self.index in (None, idx):
            self.index = idx
            self.original = records[idx]
            self.list.selection_set(idx)
            self.list.see(idx)
        self.summary()

if __name__ == "__main__":
    if "--train" in sys.argv:
        model = train(json.loads(CORPUS.read_bytes()))
        print(f"Profil activé · {len(model['fiches'])} fiches")
    else:
        root = tk.Tk()
        window = Window(root)
        root.mainloop()
