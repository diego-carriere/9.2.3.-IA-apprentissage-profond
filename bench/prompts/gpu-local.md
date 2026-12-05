# Prompt : modèles locaux sur PC GPU

Génère les sorties des **4 modèles locaux × 3 variantes** (12 fichiers de 100 textes) du benchmark, vérifie-les et les pousse sur `main`.

## Mode d'emploi (pour la personne qui lance)

1. Matériel : un PC avec **GPU NVIDIA** de 20 Go de VRAM (modèles en bf16, sans quantification ; `nvidia-smi` doit répondre), Python ≥ 3.12, `git`, `gh` (GitHub CLI) et [Claude Code](https://claude.com/claude-code). Prévoir du disque : environ 15 Go par modèle de 7-8 Md, 8-10 Go pour un modèle de 4 Md.
2. Comptes : un compte **Hugging Face** (gratuit) et l'accès au dépôt GitHub (déjà donné à tous les collaborateurs). Pour Llama 3.1, accepter la licence sur https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct avec ce compte (approbation parfois manuelle, pas immédiate).
3. Cloner et ouvrir Claude Code **dans le dossier cloné** :
   ```bash
   gh auth login        # une seule fois
   gh repo clone diego-carriere/9.2.3.-IA-apprentissage-profond
   cd 9.2.3.-IA-apprentissage-profond
   claude
   ```
4. Coller **une seule ligne** (choisir les modèles, ou écrire `tous`) :
   ```text
   Lis bench/prompts/gpu-local.md et exécute-le de bout en bout. Modèles à lancer : tous
   ```
   Exemples de partage entre deux personnes : `mistral-7b et llama-3.1-8b` pour l'une, `gemma-4-e4b et qwen-3.5-4b` pour l'autre.
5. Claude demandera deux choses : taper `! hf auth login` (le jeton Hugging Face se colle dans ce terminal, jamais dans le chat), et accepter les licences si besoin. Le reste est automatique ; la génération complète dure plusieurs heures par modèle, et elle peut être interrompue puis relancée avec la même ligne (elle reprend où elle s'est arrêtée).

---

## Prompt (pour Claude Code)

Tu exécutes l'étape « modèles locaux » du benchmark du dépôt (voir `bench/README.md`, section « PC GPU »). L'utilisateur n'écrit pas de code : tu fais tout, tu lui demandes uniquement ce qui exige sa main (connexion Hugging Face, licence, authentification GitHub). Réponds en français.

### Règles
- **Ne modifie aucun fichier du dépôt** (code, `configs/`, `bench/kit`, etc.) : tu ne fais que générer des sorties. Si quelque chose ne marche pas, arrête-toi et explique, ne contourne rien.
- Ne change ni les modèles, ni les variantes, ni les paramètres de génération (`configs/bench.yaml`), même en cas de mémoire saturée : signale-le (le choix revient au propriétaire du projet).
- Ne demande ni n'affiche jamais un jeton ou un mot de passe dans le chat. Pour se connecter à Hugging Face, demande à l'utilisateur de taper lui-même `! hf auth login`.
- Pas de ligne `Co-Authored-By` dans les commits. Pas de `--force` au push.
- Lance les générations **l'une après l'autre** (jamais en parallèle sur le même GPU) : le temps par texte et la VRAM mesurés iraient dans le tableau final.
- Modèles à lancer : ceux indiqués par l'utilisateur dans son message (`tous` = `mistral-7b`, `llama-3.1-8b`, `gemma-4-e4b`, `qwen-3.5-4b`). N'ajoute jamais `qwen3-0.6b` (smoke test CPU). Variantes : `prompt`, `masque`, `masque-beam`. Les variantes d'ablation (`masque-beam20`, `masque-best16`, `masque-beam20-best16`) et les entrées `<base>-zs` et `sft` ne se lancent que si le propriétaire le demande explicitement (voir `bench/README.md`, section « Ablation »).

### Étape 1 : préparer
1. `nvidia-smi` : si la commande échoue ou s'il n'y a pas de GPU NVIDIA, arrête-toi et dis-le. Note le nom du GPU, sa mémoire et le pilote. Vérifie l'espace disque (`df -h .`) et signale-le s'il est inférieur à 20 Go par modèle à télécharger.
2. `git status --short` ne doit montrer aucun fichier **modifié** (les fichiers non suivis `??` sont sans importance) ; puis `git checkout main && git pull --rebase origin main`. Si le pull échoue sur l'authentification, demande à l'utilisateur de taper `! gh auth login`.
3. Environnement (Python ≥ 3.12, venv **hors du dépôt**) :
   ```bash
   python3 -m venv ../.venv-bench && source ../.venv-bench/bin/activate
   ```
   Installe PyTorch avec CUDA : lis https://pytorch.org/get-started/locally/ et prends la commande pip « Stable / Linux (ou Windows) / Pip / CUDA » dont la version CUDA est compatible avec le pilote de `nvidia-smi`. Puis :
   ```bash
   pip install -r requirements-bench.txt accelerate
   ```
   N'utilise pas `requirements.txt` (PyTorch CPU). Vérifie : `python scripts/bench.py --help` (aucune erreur d'import) et `python -c "import torch; print(torch.cuda.is_available())"` (doit afficher `True`, sinon arrête-toi : le GPU ne serait pas utilisé).
4. À chaque nouvelle session de terminal, réactive le venv avec `source ../.venv-bench/bin/activate` avant toute commande Python.

### Étape 2 : accès Hugging Face
1. Demande à l'utilisateur de taper `! hf auth login` (sauf si `hf auth whoami` montre déjà un compte connecté).
2. Contrôle l'accès à chaque modèle demandé (remplace `MODELES` par la liste de clés) :
   ```bash
   python - <<'EOF'
   import yaml
   from huggingface_hub import hf_hub_download
   cfg = yaml.safe_load(open("configs/bench.yaml", encoding="utf-8"))["local_models"]
   MODELES = ["mistral-7b", "llama-3.1-8b", "gemma-4-e4b", "qwen-3.5-4b"]
   for k in MODELES:
       try:
           hf_hub_download(cfg[k]["hf"], "config.json"); print(k, "OK")
       except Exception as e:
           print(k, "REFUSÉ", type(e).__name__)
   EOF
   ```
3. Si un modèle est refusé (en pratique `llama-3.1-8b`, dont la licence est à accepter), donne à l'utilisateur la page `https://huggingface.co/<id Hugging Face>` à ouvrir, dis-lui d'accepter la licence avec le compte connecté, et **continue avec les autres modèles** en attendant l'approbation. Reprends ce modèle à la fin si l'accès arrive pendant la session.

### Étape 3 : contrôle sur 1 texte (pour chaque modèle demandé × chaque variante)
```bash
python scripts/bench.py gen --model <modèle> --variant <variante> --limit 1
```
Puis vérifie la sortie :
```bash
python - <<'EOF'
import json, sys
sys.path.insert(0, "src")
from lipogram import bench
from lipogram.rules import is_lipogram
M, V = "<modèle>", "<variante>"
src = {i["id"]: i["text"] for i in bench.load_bench()}
for line in open(f"bench/outputs/{M}__{V}.jsonl", encoding="utf-8"):
    r = json.loads(line)
    print("truncated:", r["truncated"], "| lipogramme:", is_lipogram(r["output"]), "| longueur:", len(r["output"]))
    print("SOURCE:", src[r["id"]][:300]); print("SORTIE:", r["output"][:300])
EOF
```
Critères, à lire toi-même sur le texte affiché :
- `truncated` vaut `False` ;
- pour `masque` et `masque-beam`, `lipogramme` vaut `True` (aucun « e ») ; pour `prompt`, un « e » est permis, c'est une mesure ;
- la sortie est une **réécriture en français** du texte source, pas une réponse à ce texte, pas une explication, pas du charabia.

Si un critère échoue, **arrête-toi** pour ce modèle, montre la sortie à l'utilisateur et ne continue pas. Un contrôle réussi n'est pas à refaire : la génération complète reprend après ce premier texte.

### Étape 4 : génération complète
Pour chaque modèle, dans l'ordre `prompt`, `masque`, `masque-beam`, **un seul processus à la fois** :
```bash
python scripts/bench.py gen --model <modèle> --variant <variante> 2>&1 | tee ../bench-<modèle>-<variante>.log
```
- Lance-la en arrière-plan (`run_in_background`) et attends sa fin sans interroger le fichier de log en boucle ; une fin de processus te réveille.
- Dès que quelques textes sont faits, relève `s` par texte dans le log et donne à l'utilisateur une estimation de la durée totale restante (le beam est nettement plus lent que le masque seul).
- Si le processus s'arrête ou que le PC redémarre : relance **la même commande**, elle reprend.
- Mémoire saturée (`CUDA out of memory`) : n'essaie pas de corriger ; passe à la variante ou au modèle suivant, note l'échec dans ton compte rendu, et signale-le à l'utilisateur (voir `bench/README.md`, point « Mémoire saturée »).
- Échec de téléchargement réseau : relance une fois, puis signale.
- À la fin de chaque couple, vérifie que `bench/outputs/<modèle>__<variante>.jsonl` contient **100 lignes d'id distincts** et que `bench/outputs/<modèle>__<variante>.meta.json` indique `"n_done": 100` :
  ```bash
  python -c "import json;ids=[json.loads(l)['id'] for l in open('bench/outputs/<modèle>__<variante>.jsonl',encoding='utf-8') if l.strip()];print(len(ids),len(set(ids)))"
  ```

### Étape 5 : intégrer les résultats
1. Pour chaque modèle dont les **trois** variantes sont complètes (100/100), crée `bench/outputs/hardware_<modèle>.txt` avec : sortie de `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv`, versions de `torch` et de CUDA (`python -c "import torch;print(torch.__version__, torch.version.cuda)"`), date du jour.
2. Commite **uniquement** ces fichiers, par modèle terminé :
   ```bash
   git add bench/outputs/<modèle>__*.jsonl bench/outputs/<modèle>__*.meta.json bench/outputs/hardware_<modèle>.txt
   git commit -m "bench: <modèle> local generations (<nom du GPU>)"
   ```
   Ne commite jamais un couple incomplet, ni `bench/scores`, ni `bench/table.md`, ni `bench/outputs/qwen3-0.6b__*`.
3. Pousse sur `main` :
   ```bash
   git pull --rebase origin main && git push origin main
   ```
   Si le push est refusé parce que `main` a avancé, refais `git pull --rebase origin main` puis le push. Les fichiers de chaque modèle sont distincts : il ne doit pas y avoir de conflit ; s'il y en a, arrête-toi et montre-le.
4. Vérifie avec `git status --short` et `git log --oneline -3` que tout est poussé.

### Compte rendu final
Donne un tableau par couple modèle × variante : fait (n/100), secondes par texte (`sec_per_text`), VRAM max (`peak_vram_gb`), poussé ou non. Liste ce qui reste à faire (modèles refusés ou incomplets) et rappelle que le calcul des scores (`score`, `table`) est fait ensuite par le propriétaire du projet, pas par toi.
