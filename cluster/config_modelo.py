"""Lê modelos.json e devolve o que os scripts .sh/.sbatch precisam. Uso interno.

    python3 cluster/config_modelo.py locais            -> apelidos dos modelos locais
    python3 cluster/config_modelo.py gguf  gemma31b    -> caminho do .gguf baixado
    python3 cluster/config_modelo.py args  gemma31b    -> opções do llama-server (uma por linha)
    python3 cluster/config_modelo.py baixar gemma31b   -> repo, padrão do arquivo, pasta destino
"""
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CFG = json.load(open(RAIZ / "modelos.json", encoding="utf-8"))


def pasta(apelido):
    return RAIZ / "modelos" / apelido


def achar_gguf(apelido):
    """O .gguf principal do modelo (ignora projetor de imagem e drafter de MTP)."""
    ruins = ("mmproj", "mtp")
    arqs = [p for p in pasta(apelido).rglob("*.gguf") if not any(r in p.name.lower() for r in ruins)]
    if not arqs:
        sys.exit(f"ERRO: nenhum .gguf em {pasta(apelido)}. Rodou o cluster/03_baixar_modelos.sh?")
    # modelos grandes às vezes vêm em partes (-00001-of-00002.gguf): o llama.cpp quer a primeira
    partes = sorted(p for p in arqs if "-00001-of-" in p.name)
    if partes:
        return partes[0]
    if len(arqs) > 1:
        sys.exit(f"ERRO: mais de um .gguf em {pasta(apelido)}: {[a.name for a in arqs]}. Deixe só um.")
    return arqs[0]


def main():
    acao = sys.argv[1]
    if acao == "locais":
        print("\n".join(k for k, v in CFG.items() if isinstance(v, dict) and "repo_hf" in v))
        return
    apelido = sys.argv[2]
    if apelido not in CFG or "repo_hf" not in CFG[apelido]:
        sys.exit(f"ERRO: '{apelido}' não é um modelo local em modelos.json")
    m = CFG[apelido]
    if acao == "gguf":
        print(achar_gguf(apelido))
    elif acao == "args":
        print("\n".join(CFG["_comum"]["args_servidor"] + m.get("args_servidor", [])))
    elif acao == "baixar":
        print(m["repo_hf"], m["padrao_gguf"], pasta(apelido))
    else:
        sys.exit(f"ação desconhecida: {acao}")


if __name__ == "__main__":
    main()
