import json, os, sys, subprocess, shutil, re, yaml, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT); sys.path.insert(0, str(ROOT / "src"))
KEY, OUTD, EPS, VARIANTS = "sft-gemma-4-e4b-qdora", "models/sft_gemma_4_e4b_qdora", [2, 5], ["prompt", "masque"]
if not shutil.which("java"):
    import jdk4py; os.environ["PATH"] = str(Path(jdk4py.JAVA).parent) + os.pathsep + os.environ["PATH"]
cfg = ROOT / "configs/bench.yaml"
for e in EPS:
    t = cfg.read_text(encoding="utf-8")
    if f"\n  {KEY}-e{e}:" not in t:
        entry = f"  {KEY}-e{e}: {{hf: {OUTD}/epoch_{e:02d}, dtype: bfloat16, load_in_4bit: true, fewshot: false}}\n"
        cfg.write_text(t.replace("\nvariants:", "\n" + entry + "variants:", 1), encoding="utf-8")
    for v in VARIANTS:
        r = subprocess.run([sys.executable, "scripts/bench.py", "gen", "--model", f"{KEY}-e{e}", "--variant", v], capture_output=True, text=True)
        print("gen", e, v, r.returncode, r.stdout[-200:], flush=True)
    r = subprocess.run([sys.executable, "scripts/bench.py", "score", "--only", f"{KEY}-e{e}__*"], capture_output=True, text=True)
    print("score", e, r.returncode, (r.stdout + r.stderr)[-300:], flush=True)
# perte de validation par époque (la courbe de ce run a été perdue à l arrêt anticipé)
try:
    import gc
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel
    from lipogram.generate import build_messages
    HF = "google/gemma-4-E4B-it"; tok = AutoTokenizer.from_pretrained(HF)
    END = tok.apply_chat_template([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "REP"}], tokenize=False).split("REP", 1)[1].rstrip("\n")
    val = [json.loads(l) for l in open("data/processed/sft/val.jsonl", encoding="utf-8") if l.strip()]
    def ex(r):
        p = tok.apply_chat_template(build_messages(r["source"], False), add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True)["input_ids"]
        a = tok(r["target"] + END, add_special_tokens=False)["input_ids"]
        return (p + a, [-100] * len(p) + a) if len(p) + len(a) <= 1024 else None
    exs = [x for x in map(ex, val) if x]
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(HF, dtype=torch.bfloat16, device_map={"": 0}, quantization_config=q)
    model = PeftModel.from_pretrained(base, f"{OUTD}/epoch_01", adapter_name="e1")
    for e in range(2, 6): model.load_adapter(f"{OUTD}/epoch_{e:02d}", adapter_name=f"e{e}")
    model.eval(); rows = []
    for e in range(1, 6):
        model.set_adapter(f"e{e}"); L = []
        with torch.no_grad():
            for ids, lab in exs:
                L.append(model(input_ids=torch.tensor([ids]).cuda(), labels=torch.tensor([lab]).cuda()).loss.item())
        rows.append((e, sum(L) / len(L))); print("perte val époque", e, round(rows[-1][1], 3), flush=True)
    Path("bench/finetune").mkdir(parents=True, exist_ok=True)
    Path("bench/finetune/sft-gemma-4-e4b-qdora_pertes_val.csv").write_text("epoque,perte_val\n" + "\n".join(f"{e},{l:.3f}" for e, l in rows), encoding="utf-8")
except Exception as ex_:
    print("perte de validation non calculée :", repr(ex_)[:400], flush=True)
print("EVAL-QDORA-DONE", flush=True)
