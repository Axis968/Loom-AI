# Windows 11 · installation Nérial

## Tester les sources, sans poids

Prévoir Git et Python 3.12 x64. Ce parcours reproduit les dépendances CPU utilisées en CI ; la référence épinglée ci-dessous contient le code de Phase 1. Aucun tag Nérial, compte GitHub, fichier `initial.pt` ou outil `gh` n’est requis pour les tests. L’environnement Python de Micro reste indépendant.

~~~powershell
git clone https://github.com/Loom-Inc/Loom-AI.git
Set-Location Loom-AI
git switch --detach b479373bfc0a7a88c4421464e323c515664494a0
if ($LASTEXITCODE -ne 0) { throw 'Révision Phase 1 introuvable' }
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
~~~

**CPU** — backend de contrôle. La CI teste Python 3.12 et torch 2.9.1 sur Linux ; cela ne constitue pas une validation Windows de cette combinaison. Les anciens essais Windows rapportaient Python 3.15.2 et torch 2.16.0+cpu.

**CUDA** — choisir cu128 pour les essais NVIDIA avec un pilote compatible. Relever nvidia-smi, torch.version.cuda et torch.cuda.get_device_name(0). Arrêter si CUDA est indisponible.

**XPU** — installer un pilote Intel compatible et utiliser le canal stable XPU. La version n'est pas figée tant que la première installation n'a pas été validée. Archiver la sortie de pip freeze et le pilote, puis figer le couple retenu. Vérifier torch.xpu.get_device_name(0). La détection OpenCL seule ne valide pas PyTorch.

## Facultatif : utiliser une initialisation déjà autorisée

Au 23 décembre 2026, la release `nerial-phase1-v1` n’est pas publiée. Ne lancez pas la récupération automatique pour les tests ci-dessus. Une copie autorisée de `initial.pt` peut être vérifiée par `python -m nerial.tools.checkpoint --verify chemin/initial.pt`, puis fournie au moteur via `--checkpoint`. Le manifeste et le fichier sont deux choses distinctes : le manifeste seul ne contient pas les poids. Le téléchargement automatique écrit sous runs/official et refuse un asset existant incorrect. Le système de fichiers doit accepter les liens physiques, notamment NTFS.

[PyTorch CPU/CUDA](https://pytorch.org/get-started/previous-versions/) · [PyTorch Intel](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html) · [Étape suivante](TEAM-PROTOCOL.md)
