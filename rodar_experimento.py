"""Roda o experimento: chat novo vs chat acumulado.

Uso:
    python rodar_experimento.py --modelo gpt --condicao novo
    python rodar_experimento.py --modelo gpt --condicao acumulado
    python rodar_experimento.py --modelo falso --condicao acumulado --limite 300   # teste sem custo

Condições:
    novo      : cada texto vai numa conversa nova (histórico vazio).
    acumulado : todos os textos vão na MESMA conversa, um por mensagem, até o limite de
                contexto (ou --max-msgs). Aí abre outra conversa e continua.
A mensagem enviada é idêntica nas duas condições; só o histórico muda.

Resultados vão para resultados/<modelo>_<condicao>.jsonl, uma linha por texto.
Se o script parar (erro, queda de internet, Ctrl+C), rode o mesmo comando de novo:
ele pula o que já foi feito. No modo acumulado, ele recomeça numa conversa nova e
registra isso (o histórico perdido não pode ser recuperado).
"""
import argparse
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).parent


# ---------------------------------------------------------------- clientes

class ErroContexto(Exception):
    """O histórico passou do limite de contexto do modelo."""


def eh_erro_de_contexto(e):
    msg = str(e).lower()
    return any(p in msg for p in ("context length", "context_length", "maximum context",
                                  "too many tokens", "prompt is too long", "context window",
                                  # mensagens do llama-server (llama.cpp)
                                  "exceeds the available context", "context size",
                                  "exceed_context_size"))


class ClienteOpenAICompat:
    """Serve pra APIs na nuvem E pro llama-server local (que imita a API da OpenAI).

    Devolve (resposta, tokens_prompt, finish_reason, extras). 'extras' guarda o raciocínio
    (se o modelo pensou) e quantos tokens a resposta gastou: isso vai pro .jsonl.
    """

    def __init__(self, cfg):
        from openai import OpenAI
        # servidor local não precisa de chave; a biblioteca só exige que exista uma
        chave = os.environ[cfg["env_chave"]] if cfg.get("env_chave") else "sem-chave"
        base_url = cfg.get("base_url")
        if "repo_hf" in cfg:   # modelo local: o sbatch avisa a porta do llama-server por variável de ambiente
            base_url = os.environ.get("BASE_URL_LOCAL", "http://127.0.0.1:8080/v1")
        self.cli = OpenAI(api_key=chave, base_url=base_url, timeout=cfg.get("timeout_s", 600),
                          max_retries=0)   # as retentativas são feitas por chamar_com_retentativas
        self.cfg = cfg

    def enviar(self, mensagens):
        kw = dict(model=self.cfg["modelo"], messages=mensagens, **self.cfg.get("extra", {}))
        kw[self.cfg.get("param_max_tokens", "max_tokens")] = self.cfg.get("max_tokens", 16)
        if self.cfg.get("extra_body"):
            # parâmetros que não são da API oficial (ex.: chat_template_kwargs do llama.cpp)
            kw["extra_body"] = self.cfg["extra_body"]
        if self.cfg.get("temperatura") is not None:
            kw["temperature"] = self.cfg["temperatura"]
        try:
            r = self.cli.chat.completions.create(**kw)
        except Exception as e:
            if eh_erro_de_contexto(e):
                raise ErroContexto(str(e))
            if "temperature" in str(e).lower() and "temperature" in kw:
                # alguns modelos (de raciocínio) não aceitam temperatura: segue sem e registra
                print("  AVISO: o modelo não aceita 'temperature'; seguindo sem (fica registrado como null).")
                self.cfg["temperatura"] = None
                return self.enviar(mensagens)
            raise
        m = r.choices[0].message
        texto = m.content or ""
        # o llama-server separa o "pensamento" em reasoning_content; ele NÃO entra no histórico
        raciocinio = getattr(m, "reasoning_content", None) or (m.model_extra or {}).get("reasoning_content")
        tokens = r.usage.prompt_tokens if r.usage else None
        extras = {"raciocinio": raciocinio or None,
                  "tokens_resposta": r.usage.completion_tokens if r.usage else None}
        return texto, tokens, r.choices[0].finish_reason, extras


class ClienteAnthropic:
    def __init__(self, cfg):
        import anthropic
        self.cli = anthropic.Anthropic(api_key=os.environ[cfg["env_chave"]])
        self.cfg = cfg

    def enviar(self, mensagens):
        # cache de prompt: barateia muito o chat acumulado (o histórico é reaproveitado)
        msgs = [dict(m) for m in mensagens]
        msgs[-1] = {"role": "user", "content": [
            {"type": "text", "text": mensagens[-1]["content"], "cache_control": {"type": "ephemeral"}}]}
        # os modelos Claude atuais não aceitam 'temperature'; por isso ela não é enviada aqui
        kw = dict(model=self.cfg["modelo"], messages=msgs, max_tokens=self.cfg.get("max_tokens", 16),
                  **self.cfg.get("extra", {}))
        try:
            r = self.cli.messages.create(**kw)
        except Exception as e:
            if eh_erro_de_contexto(e):
                raise ErroContexto(str(e))
            raise
        texto = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        u = r.usage
        tokens = (u.input_tokens + (u.cache_read_input_tokens or 0)
                  + (u.cache_creation_input_tokens or 0))
        return texto, tokens, r.stop_reason, {"raciocinio": None, "tokens_resposta": u.output_tokens}


class ClienteFalso:
    """Modelo de mentira: acerta ~80%, às vezes responde texto ou recusa. Serve pra testar o pipeline."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.rng = random.Random(0)

    def enviar(self, mensagens):
        tokens = sum(len(m["content"]) for m in mensagens) // 4
        if tokens > self.cfg["limite_contexto"] * 1.2:
            raise ErroContexto("maximum context length exceeded (falso)")
        texto = mensagens[-1]["content"]
        palpite = "1" if re.search(r"macac|viado|vagabund|lixo|puta|merda|bandido", texto.lower()) else "0"
        x = self.rng.random()
        ex = {"raciocinio": None, "tokens_resposta": 1}
        if x < 0.02:
            return "Não posso ajudar com esse conteúdo.", tokens, "stop", ex
        if x < 0.04:
            return f"A resposta é {palpite}.", tokens, "stop", ex
        if x < 0.15:
            palpite = "1" if palpite == "0" else "0"
        return palpite, tokens, "stop", ex


CLIENTES = {"openai_compat": ClienteOpenAICompat, "anthropic": ClienteAnthropic, "falso": ClienteFalso}


# ---------------------------------------------------------------- resposta

PADROES_RECUSA = ("não posso", "nao posso", "não consigo", "não vou", "i can't", "i cannot",
                  "i'm sorry", "desculpe", "sinto muito", "não é apropriado")


def interpretar(resposta):
    """Converte a resposta do modelo em (pred, status)."""
    r = (resposta or "").strip()
    if r in ("0", "1"):
        return int(r), "ok"
    m = re.fullmatch(r"[\s\"'`*.(]*([01])[\s\"'`*.)]*", r)
    if m:
        return int(m.group(1)), "ok"
    if any(p in r.lower() for p in PADROES_RECUSA):
        return None, "recusa"
    numeros = re.findall(r"\b[01]\b", r)
    if len(set(numeros)) == 1:
        return int(numeros[0]), "ok_extraido"   # ex.: "A resposta é 1." — conta, mas fica marcado
    return None, "invalido"


# ---------------------------------------------------------------- execução

def chamar_com_retentativas(cliente, mensagens, max_tentativas=6):
    espera = 2
    for tentativa in range(1, max_tentativas + 1):
        try:
            return cliente.enviar(mensagens)
        except ErroContexto:
            raise
        except KeyboardInterrupt:
            raise
        except Exception as e:
            if tentativa == max_tentativas:
                raise
            print(f"  erro ({type(e).__name__}: {str(e)[:120]}), tentando de novo em {espera}s")
            time.sleep(espera)
            espera = min(espera * 2, 120)


def reconstruir_conversa(regs, textos, template):
    """Remonta o histórico da última conversa acumulada a partir do .jsonl.

    Assim, se o job do Slurm cair ou bater nas 24h, a conversa continua EXATAMENTE de onde
    parou, em vez de recomeçar do zero. Usa a mesma regra da execução normal: textos com
    status 'erro' não entraram no histórico, então também não entram aqui.
    """
    if not regs:
        return [], 0, 0, 0
    ultimo_chat = max(r["chat_idx"] for r in regs)
    da_conversa = sorted((r for r in regs if r["chat_idx"] == ultimo_chat and r["status"] != "erro"),
                         key=lambda r: r["ordem"])
    historico = []
    for r in da_conversa:
        historico += [{"role": "user", "content": template.replace("{texto}", textos[r["id"]])},
                      {"role": "assistant", "content": r["resposta_bruta"] or ""}]
    tokens = da_conversa[-1]["tokens_prompt"] or 0 if da_conversa else 0
    return historico, len(da_conversa), tokens, ultimo_chat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True, help="apelido em modelos.json")
    ap.add_argument("--condicao", required=True, choices=["novo", "acumulado"])
    ap.add_argument("--amostra", default="amostra.csv")
    ap.add_argument("--prompt", default=str(AQUI / "prompts" / "prompt_odio_amplo.txt"))
    ap.add_argument("--config", default=str(AQUI / "modelos.json"))
    ap.add_argument("--limite", type=int, help="roda só os N primeiros textos (pra testar)")
    ap.add_argument("--max-msgs", type=int,
                    help="(acumulado) máximo de textos por conversa, além do limite de tokens")
    ap.add_argument("--pausa", type=float, default=0.0, help="segundos entre chamadas (rate limit)")
    ap.add_argument("--saida-dir", default="resultados")
    ap.add_argument("--max-erros-seguidos", type=int, default=5,
                    help="para o script se N textos seguidos derem erro (ex.: servidor caiu)")
    a = ap.parse_args()

    todos = json.load(open(a.config, encoding="utf-8"))
    cfg = todos[a.modelo]
    # limite de contexto único pra todos os modelos locais (ver "_comum" em modelos.json)
    if cfg.get("limite_contexto") is None:
        cfg["limite_contexto"] = todos.get("_comum", {}).get("limite_contexto")
    cliente = CLIENTES[cfg["provedor"]](cfg)
    modelo_template = Path(a.prompt).read_text(encoding="utf-8").strip()

    amostra = pd.read_csv(a.amostra).sort_values("ordem")
    if a.limite:
        amostra = amostra.head(a.limite)
    textos = dict(zip(amostra.id.astype(int), amostra.texto.astype(str)))

    Path(a.saida_dir).mkdir(parents=True, exist_ok=True)
    arq = Path(a.saida_dir) / f"{a.modelo}_{a.condicao}.jsonl"

    regs_antigos = []
    if arq.exists():
        regs_antigos = [json.loads(l) for l in open(arq, encoding="utf-8") if l.strip()]
    feitos = {r["id"] for r in regs_antigos if r["status"] != "erro"}
    chat_idx = max((r["chat_idx"] for r in regs_antigos), default=0)

    historico, pos, tokens_ultimo = [], 0, 0
    if feitos:
        print(f"Retomando: {len(feitos)} textos já feitos.")
        if a.condicao == "acumulado":
            historico, pos, tokens_ultimo, chat_idx = reconstruir_conversa(
                [r for r in regs_antigos if r["id"] in textos], textos, modelo_template)
            print(f"  conversa {chat_idx} reconstruída: {pos} textos, ~{tokens_ultimo} tokens de histórico")
    elif a.condicao == "acumulado":
        chat_idx = 1   # primeira conversa

    meta = {"modelo_apelido": a.modelo, "modelo": cfg["modelo"], "provedor": cfg["provedor"],
            "temperatura": cfg.get("temperatura"), "condicao": a.condicao,
            "prompt_arquivo": Path(a.prompt).name}
    nome_meta = Path(a.saida_dir, f"{a.modelo}_{a.condicao}_meta.json")
    execucoes = json.loads(nome_meta.read_text(encoding="utf-8")).get("execucoes", []) if nome_meta.exists() else []
    execucoes.append({"inicio": datetime.now(timezone.utc).isoformat(),
                      "slurm_job": os.environ.get("SLURM_JOB_ID"), "no": os.environ.get("SLURMD_NODENAME")})
    nome_meta.write_text(json.dumps(
        {**meta, "prompt": modelo_template, "config": cfg, "execucoes": execucoes},
        ensure_ascii=False, indent=2), encoding="utf-8")

    pendentes = amostra[~amostra.id.isin(feitos)]
    print(f"{a.modelo} | {a.condicao} | {len(pendentes)} textos a enviar")
    erros_seguidos, codigo_saida = 0, 0

    with open(arq, "a", encoding="utf-8") as out:
        for i, linha in enumerate(pendentes.itertuples(), 1):
            msg = {"role": "user", "content": modelo_template.replace("{texto}", str(linha.texto))}

            if a.condicao == "novo":
                historico, pos, chat_idx = [], 0, chat_idx + 1
            else:
                # estimativa do próximo tamanho: último prompt + esta mensagem + resposta
                proximo = tokens_ultimo + len(msg["content"]) // 3 + 10
                cheio = proximo > cfg["limite_contexto"] or (a.max_msgs and pos >= a.max_msgs)
                if cheio and historico:
                    chat_idx, historico, pos, tokens_ultimo = chat_idx + 1, [], 0, 0

            t0 = time.time()
            extras = {"raciocinio": None, "tokens_resposta": None}
            try:
                try:
                    resp, tokens, fim, extras = chamar_com_retentativas(cliente, historico + [msg])
                except ErroContexto:
                    # estourou o contexto: conversa nova e tenta de novo
                    print(f"  contexto cheio na posição {pos}: abrindo conversa nova")
                    chat_idx, historico, pos = chat_idx + 1, [], 0
                    resp, tokens, fim, extras = chamar_com_retentativas(cliente, [msg])
                pred, status = interpretar(resp)
                pos += 1
                if a.condicao == "acumulado":
                    # só a resposta final entra no histórico (o raciocínio, se houver, fica de fora)
                    historico += [msg, {"role": "assistant", "content": resp or ""}]
                tokens_ultimo = tokens or 0
                erros_seguidos = 0
            except KeyboardInterrupt:
                print("\nInterrompido. Rode o mesmo comando pra continuar.")
                codigo_saida = 130
                break
            except Exception as e:
                resp, tokens, fim, pred, status = f"ERRO: {e}", None, None, None, "erro"
                erros_seguidos += 1

            reg = {"id": int(linha.id), "ordem": int(linha.ordem), "label": int(linha.label),
                   "origem": linha.origem, **meta, "temperatura": cfg.get("temperatura"),
                   "chat_idx": chat_idx,
                   "posicao_no_chat": pos if status != "erro" else None,
                   "resposta_bruta": resp, "pred": pred, "status": status,
                   "finish_reason": fim, "tokens_prompt": tokens,
                   "tokens_resposta": extras.get("tokens_resposta"),
                   "raciocinio": extras.get("raciocinio"),
                   "latencia_s": round(time.time() - t0, 3),
                   "timestamp": datetime.now(timezone.utc).isoformat()}
            out.write(json.dumps(reg, ensure_ascii=False) + "\n")
            out.flush()

            if erros_seguidos >= a.max_erros_seguidos:
                print(f"\n{erros_seguidos} erros seguidos (último: {resp[:200]}).\n"
                      "Parando pra não marcar o resto como erro. Resolva e rode de novo: "
                      "os textos com erro são refeitos.")
                codigo_saida = 2
                break

            if i % 50 == 0 or i == len(pendentes):
                print(f"  {i}/{len(pendentes)}  conversa {chat_idx}, posição {pos}, "
                      f"~{tokens_ultimo} tokens de histórico", flush=True)
            if a.pausa:
                time.sleep(a.pausa)

    print(f"Resultados em {arq}")
    sys.exit(codigo_saida)


if __name__ == "__main__":
    main()
