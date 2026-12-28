"""ruby configure MODEL: the layout, context, KV cache and MTP that fit these cards, as a server command and a registry entry."""
import os
import shlex

from . import fit, planner
from .common import GB, KitError, card_live, clean, confirm, k, write_file
from .inspector import find


def mmproj_for(path, rb):
    """the projector the manifest pairs with this file, when it is in the same folder."""
    base = os.path.basename(path)
    for m in rb.load_manifest()["models"].values():
        if m.get("mmproj") and any(os.path.basename(q["files"][0]["path"]) == base for q in m["quants"].values()):
            p = os.path.join(os.path.dirname(path), m["mmproj"].get("name") or os.path.basename(m["mmproj"]["path"]))
            if os.path.isfile(p):
                return p
    return None


def known(path, rb):
    """(manifest key, title, quant) of a file the manifest lists, else (None, file name, "?")."""
    base = os.path.basename(path)
    for key, m in rb.load_manifest()["models"].items():
        for q, d in m["quants"].items():
            if os.path.basename(d["files"][0]["path"]) == base:
                return key, m["title"], q
    return None, base, "?"


def entry_for(L, f, ctx, rb, mdir, mmproj=None):
    """a ruby-models.json entry, as ruby add writes it, with the VRAM numbers of the real fit."""
    def rel(p):
        return os.path.basename(p) if p and os.path.dirname(os.path.abspath(p)) == os.path.abspath(mdir) else p

    key, title, quant = known(L.path, rb)
    arch = "inkling" if L.c.family == "inkling" else "qwen4" if getattr(L.c, "qwen4", False) else "qwen"
    e = {"title": title, "quant": quant, "arch": arch, "file": rel(L.path), "mmproj": rel(mmproj), "ctx": ctx, "kv": f.kv, "slots": f.slots,
         "mtp": "auto" if f.mtp else 0, "split": bool(f.split), "vram": planner.registry_vram(f, ctx, rb.need_gb),
         "host_ram_gb": round(L.host_ram / GB, 1), "files": [rel(x.path) for x in L.m.files] + ([rel(mmproj)] if mmproj else []) +
         ([rel(L.head.path)] if L.head and f.mtp else []), "source": "configured"}
    if key:
        e["model"] = key
    if f.split == "0,1":
        e["env"] = {"G9_SPLIT": "0,1"}                       # else 1,0, as server_args sets
    return e


def cards_now(cards, use_free):
    """notes about VRAM other programs hold; with use_free, plan with what is free now."""
    notes = []
    for c in cards:
        live = card_live(c)
        if live["used"] and live["used"] > 0.3e9:
            notes.append("card %d: %.1f GB is in use now%s" % (c["index"], live["used"] / GB, "" if use_free else
                         "; the plan is for an idle card (--free-now plans with what is free)"))
            if use_free:
                c["free"] = max(0, min(c["vram"], live["total"] or c["vram"]) - live["used"] - int(0.1 * GB))
    return notes


def run(a, rb):
    mdir = rb.models_dir(a.models_dir)
    L = planner.Loaded(find(a.model, a, rb)).need_chat()
    cards = rb.detect_cards(a.vram)
    if not cards:
        raise KitError("no gfx906 card found (--vram 16 or --vram 32,32 plans for another machine)")
    notes = cards_now(cards, a.free_now)
    f, ctx = planner.pick(L, cards, a.ctx, kv=a.kv, slots=a.slots, split=True if a.split else False if a.one_card else None,
                          mtp=False if a.no_mtp else None)
    mm = None if a.no_vision else os.path.abspath(os.path.expanduser(a.mmproj)) if a.mmproj else mmproj_for(L.path, rb)
    if a.mmproj and not os.path.isfile(mm):
        raise KitError("%s not found" % a.mmproj)
    e = entry_for(L, f, ctx, rb, mdir, mm)
    rb.print_cards(cards)
    print("%s" % os.path.basename(L.path))
    print("  layout: " + ("split over cards %d and %d, the second part from layer %d" % (*f.cards, f.K) if f.split else "one card (card %d)" % f.cards[0]))
    print("  context: %s tokens%s, %s KV cache (most that fits this way: %s)" % (k(ctx), " in each of %d slots" % f.slots if f.slots > 1 else "", f.kv, k(f.max_ctx)))
    print("  MTP: " + ("on (%s)" % (os.path.basename(L.head.path) if L.head else "built-in head") if f.mtp else "off" + (
        " (with it, too little context is left)" if L.mtp and not a.no_mtp else " (no head)" if not L.mtp else "")))
    if f.kv == "q8_0" and not a.kv:
        print("  q8_0 because an f16 cache would hold less than that; --kv f16 keeps f16")
    for i, p in sorted(f.plans.items()):
        print("  card %d: %.1f GB of %.1f GB free: weights %.1f, buffers %.1f, KV %.1f" % (
            i, p.need(ctx, f.slots) / GB, f.free[i] / GB, p.weights / GB, p.buffers(f.slots) / GB,
            (p.need(ctx, f.slots) - p.weights - p.buffers(f.slots)) / GB))
    if mm:
        print("  vision: %s (runs on the CPU; no VRAM)" % os.path.basename(mm))
    if L.head_note:
        notes.append(clean(L.head_note))
    ram = rb.mem_total_gb()
    if L.host_ram and ram and ram < L.host_ram / GB + 4:
        notes.append("this model keeps %.1f GB in system memory and this machine has %.0f GB: expect it to read from disk" % (L.host_ram / GB, ram))
    if ctx < planner.COMFORT and not a.ctx:
        notes.append("under 32K tokens is short for coding agents")
    if f.kv == "f16" and not a.kv and not a.ctx and L.c.kv_q8 and ctx < min(L.c.n_ctx_train, planner.TARGET):
        q8 = max((w for w in planner.ways(L, cards, kv="q8_0", slots=a.slots, split=bool(f.split)) if w.mtp == f.mtp), key=lambda w: w.max_ctx)
        notes.append("a q8_0 cache holds %s: --kv q8_0" % k(q8.max_ctx))
    if f.split and not a.split:
        one = max(planner.ways(L, cards, kv=a.kv, slots=a.slots, split=False), key=lambda x: x.max_ctx)
        if one.max_ctx >= fit.MIN_CTX:
            notes.append("one card alone holds %s (%s KV, MTP %s): --one-card" % (k(one.max_ctx), one.kv, "on" if one.mtp else "off"))
    here = os.path.dirname(L.path)                          # the command mounts the folder the file is in
    shown = entry_for(L, f, ctx, rb, here, mm)
    for p in [x.path for x in L.m.files] + ([L.head.path] if L.head and f.mtp else []) + ([mm] if mm else []):
        if os.path.dirname(os.path.realpath(p)) != os.path.realpath(here):
            notes.append("%s is a link or in another folder: the container only sees %s, so put the file itself there for Docker" % (os.path.basename(p), here))
    for n in notes:
        print("  note: " + n)
    name = a.save or a.name or known(L.path, rb)[0] or "ruby"
    print()
    rb.print_command(shown, name, here, cards, f.cards)
    if a.write:
        path = os.path.abspath(os.path.expanduser(a.write))
        text = "#!/bin/sh\n# %s on %s, made by ruby configure\n%s\n" % (os.path.basename(L.path).replace("\n", " "), "two cards" if f.split else "one card",
                                                                      "exec " + rb.docker_command(shown, name, here, rb.devices_env(cards, f.cards)))
        if os.path.exists(path) and not confirm("%s exists. Replace it (a copy is kept)?" % path, a.yes):
            return 1
        old = write_file(path, text, 0o755)
        print("Wrote %s%s. Start the server: sh %s" % (path, " (the old one is %s)" % old if old else "", shlex.quote(path)))
    if a.save:
        rpath = rb.registry_path(mdir, a.registry)
        reg = rb.load_registry(rpath)
        if a.save in reg["models"] and not confirm("%r is recorded already. Replace its settings (a copy of the file is kept)?" % a.save, a.yes):
            return 1
        save_entry(rb, rpath, reg, a.save, e)
        print("Recorded as %r in %s; ruby serve serves it." % (a.save, rpath))
    return 0


def save_entry(rb, rpath, reg, name, e):
    """put an entry in the registry, keeping a dated copy of the old file."""
    import json
    reg["models"][name] = e
    write_file(rpath, json.dumps(reg, indent=2) + "\n", 0o644)


def add(sub, common):
    p = sub.add_parser("configure", help="the server command that fits a model to these cards")
    p.add_argument("model", help="a GGUF, or the name of a model in the models folder")
    p.add_argument("--ctx", type=int, help="this context (default: up to 131072, what fits)")
    p.add_argument("--slots", type=int, choices=range(1, 9), default=1, metavar="N", help="requests at once, each with the full context")
    p.add_argument("--kv", choices=["f16", "q8_0"])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--split", action="store_true", help="only a split over two cards")
    g.add_argument("--one-card", action="store_true", help="only one card")
    p.add_argument("--no-mtp", action="store_true")
    p.add_argument("--mmproj", help="a vision projector (default: the model's own when it is in the folder)")
    p.add_argument("--no-vision", action="store_true")
    p.add_argument("--free-now", action="store_true", help="plan with the VRAM that is free now, not with idle cards")
    p.add_argument("--name", help="the name in the command")
    p.add_argument("--save", metavar="NAME", help="record it in ruby-models.json for ruby serve")
    p.add_argument("--write", metavar="FILE.sh", help="write the Docker command to a script")
    p.add_argument("--yes", action="store_true", help="do not ask")
    common(p)
