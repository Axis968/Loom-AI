# Windows 11 · installation Nérial

Prévoir Git, Python 3.12 x64 et GitHub CLI pour les assets. Les commandes liées au tag nécessitent sa publication. Avant publication, utiliser le SHA de la PR validé par le Lead. Exécuter depuis la racine du dépôt, sans installation globale de torch. L'installation Python du projet Micro reste indépendante.

~~~powershell
git clone https://github.com/Axis968/Loom-AI.git
Set-Location Loom-AI
git fetch --tags
git switch --detach nerial-phase1-v1
if ($LASTEXITCODE -ne 0) { throw 'Tag indisponible' }
git rev-parse HEAD
$backend = 'cpu' # cpu, cu128 ou xpu
if ($backend -notin 'cpu','cu128','xpu') { throw 'Backend inconnu' }
py -3.12 -m venv ".venv-$backend"
$py = ".\.venv-$backend\Scripts\python.exe"
$torch = 'torch==2.9.1'
if ($backend -eq 'xpu') { $torch = 'torch' }
& $py -m pip install $torch --index-url "https://download.pytorch.org/whl/$backend"
if ($LASTEXITCODE -ne 0) { throw 'Installation PyTorch' }
& $py -m pip install numpy==2.2.6
& $py -m pip check
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available(),torch.xpu.is_available())"
& $py -m unittest discover -s nerial/tests -v
if ($LASTEXITCODE -ne 0) { throw 'Tests CPU' }
& $py -m nerial.tools.checkpoint
if ($LASTEXITCODE -ne 0) { throw 'Asset indisponible ou incorrect' }
& $py -m pip freeze | Set-Content "runs/official/versions-$backend.txt"
~~~

**CPU** — backend de contrôle. Les mesures pilotes Windows utilisaient Python 3.15.2 et torch 2.16.0+cpu. La configuration Python 3.12 de CI est à valider séparément.

**CUDA** — choisir cu128 pour les essais NVIDIA avec un pilote compatible. Relever nvidia-smi, torch.version.cuda et torch.cuda.get_device_name(0). Arrêter si CUDA est indisponible.

**XPU** — installer un pilote Intel compatible et utiliser le canal stable XPU. La version n'est pas figée tant que la première installation n'a pas été validée. Archiver la sortie de pip freeze et le pilote, puis figer le couple retenu. Vérifier torch.xpu.get_device_name(0). La détection OpenCL seule ne valide pas PyTorch.

Si le dépôt est privé, utiliser une session gh disposant de la lecture du dépôt. Ne jamais coller de jeton dans un rapport. Une copie préalable de initial.pt peut être vérifiée par `python -m nerial.tools.checkpoint --verify chemin/initial.pt`, puis fournie au moteur via --checkpoint. Le téléchargement automatique écrit sous runs/official et refuse un asset existant incorrect. Le système de fichiers doit accepter les liens physiques, notamment NTFS.

[PyTorch CPU/CUDA](https://pytorch.org/get-started/previous-versions/) · [PyTorch Intel](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html) · [Étape suivante](TEAM-PROTOCOL.md)
