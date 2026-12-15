"""Unified CLI: python -m mtg_rag <data|train|use> ...

    python -m mtg_rag data pull rules --file "data/MagicCompRules.txt" --recreate
    python -m mtg_rag data pull cards --recreate
    python -m mtg_rag data view --lookup "Narset"
    python -m mtg_rag data view --show-masking "Kozilek, Butcher of Truth"
    python -m mtg_rag train --tier nano --steps 200 --source both   # pretrain a GPT (SFT not built yet)
    python -m mtg_rag train --tier nano --dry-run                   # param-count preview, no training
    python -m mtg_rag train-embed --tier nano --steps 200 --source both  # contrastive encoder (Phase 5)
    python -m mtg_rag align --parent-run gen-pretrain-... --steps 200    # DPO alignment, see train_dpo.py
    python -m mtg_rag export-graph --recreate               # rebuild the FalkorDB graphs (Graph tabs)
    python -m mtg_rag use "what does trample do"            # retrieval, + a trained model once one exists
    python -m mtg_rag                                       # interactive numbered menu

With no subcommand, shows a numbered menu over the exact same cmd_*()/run() functions the
subparsers call, so there is one code path per action, not two.
"""
import argparse
import sys
from pathlib import Path

from . import ask, export_graph, ingest_cards, ingest_rules, ingest_symbology, registry, train, train_dpo, train_embed
from .config import GRAPH_NAMES
from .dataview import show_lookup, show_masking
from .models.encoder import ENCODER_PRESETS
from .models.sizing import PRESETS, describe
from .retrieve import Retriever

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")  # card text has minus signs, em dashes, accents, etc.


def cmd_data_view(args):
    r = Retriever()
    if args.lookup:
        show_lookup(r, args.lookup)
    if args.show_masking:
        show_masking(r, args.show_masking)
    if not args.lookup and not args.show_masking:
        print('Pass --lookup "<card name>" or --show-masking "<card name>".')


def cmd_train(args):
    """Pretraining only (next-token prediction over the ES corpus) - see train.py's module
    docstring for why SFT (purpose-specific fine-tuning on game_state/deck_building examples)
    isn't wired here yet: it needs a labeled dataset that doesn't exist in this repo."""
    if args.dry_run:
        params, cfg = describe(args.tier)
        print(f"tier={args.tier}: ~{params:,} params (pre-vocab-finalization estimate)\n  {cfg}")
        return
    print(f"Pretraining tier={args.tier} source={args.source} steps={args.steps} device={args.device} ...")
    preset = PRESETS[args.tier]  # the CLI only offers the 4 named presets, not a full layer editor
    run_id = train.run_pretrain(
        layers=preset["layers"], n_embd=preset["n_embd"], block_size=preset["block_size"],
        source=args.source, max_steps=args.steps, device=args.device, purpose=args.purpose,
        tier=args.tier,
        lr=args.lr, warmup_steps=args.warmup_steps, weight_decay=args.weight_decay, grad_clip=args.grad_clip,
    )
    run = registry.load_run(run_id)
    print(f"{run_id}: {run['meta']['status']} -> {registry.run_dir(run_id)}")


def cmd_train_embed(args):
    """Contrastive pretraining for the bidirectional encoder in models/encoder.py (Phase 5) -
    see train_embed.py's module docstring for how this differs from cmd_train's GPT pretraining."""
    if args.dry_run:
        params, cfg = describe(ENCODER_PRESETS[args.tier])
        print(f"tier={args.tier}: ~{params:,} params (pre-vocab-finalization estimate)\n  {cfg}")
        return
    print(f"Contrastive pretraining tier={args.tier} source={args.source} steps={args.steps} device={args.device} ...")
    run_id = train_embed.run_embed_pretrain(
        tier=args.tier, source=args.source, max_steps=args.steps, device=args.device,
    )
    run = registry.load_run(run_id)
    print(f"{run_id}: {run['meta']['status']} -> {registry.run_dir(run_id)}")


def cmd_align(args):
    """DPO post-training alignment on top of a completed gen-pretrain run - see train_dpo.py's
    module docstring for the preference-pair construction and the loss itself."""
    print(f"DPO-aligning parent={args.parent_run} source={args.source} steps={args.steps} "
          f"beta={args.beta} device={args.device} ...")
    run_id = train_dpo.run_dpo(
        args.parent_run, source=args.source, max_steps=args.steps, device=args.device, beta=args.beta,
    )
    run = registry.load_run(run_id)
    print(f"{run_id}: {run['meta']['status']} -> {registry.run_dir(run_id)}")


def cmd_symbology(args):
    """Caches Scryfall's mana/tap/loyalty symbol list to data/symbology.json - see
    ingest_symbology.py's module docstring for what this feeds (lora_base.py's custom tokens)."""
    ingest_symbology.run(args)


def cmd_export_graph(args):
    """Rebuilds one or all three FalkorDB graphs (rules/cards/combined) from the current
    Elasticsearch corpus - see export_graph.py's module docstring for each graph's shape."""
    export_graph.run(args)


def cmd_use(args):
    deck_text = Path(args.deck).read_text(encoding="utf-8") if args.deck else None
    r = Retriever()
    kw = dict(deck_text=deck_text, fmt=args.format)
    if args.question:
        ask.answer(r, " ".join(args.question), **kw)
        return
    print("MTG rules assistant. No hosted LLM: answers come from retrieval, plus a trained "
          "local model once one exists for this purpose. Tag cards as [[Name]], Ctrl-D to quit.")
    while True:
        try:
            q = input("\n> ").strip()
        except EOFError:
            break
        if q:
            ask.answer(r, q, **kw)


def build_parser():
    ap = argparse.ArgumentParser(prog="python -m mtg_rag")
    sub = ap.add_subparsers(dest="command")

    data = sub.add_parser("data", help="pull or view the Elasticsearch indices")
    data_sub = data.add_subparsers(dest="data_command")

    pull = data_sub.add_parser("pull", help="ingest rules or cards into Elasticsearch")
    pull_sub = pull.add_subparsers(dest="source", required=True)
    rules_p = pull_sub.add_parser("rules")
    rules_p.add_argument("--file", required=True, help="Comprehensive Rules .txt from magic.wizards.com/en/rules")
    rules_p.add_argument("--recreate", action="store_true", help="drop and rebuild the index")
    cards_p = pull_sub.add_parser("cards")
    cards_p.add_argument("--recreate", action="store_true")
    cards_p.add_argument("--refresh", action="store_true", help="re-download bulk files")
    cards_p.add_argument("--no-vectors", action="store_true", help="keyword search only (much faster)")

    view = data_sub.add_parser("view", help="inspect card name lookup + self-reference masking")
    view.add_argument("--lookup", help="resolve a card name to its unique ID, showing which tier matched")
    view.add_argument("--show-masking", help="show a card's oracle text before/after self-reference masking")

    train_p = sub.add_parser("train", help="pretrain a GPT model on the ES corpus (SFT not built yet)")
    train_p.add_argument("--tier", default="nano", choices=list(PRESETS), help="architecture preset")
    train_p.add_argument("--steps", type=int, default=200, help="max training steps")
    train_p.add_argument("--source", default="both", choices=["mtg-rules", "mtg-cards", "both"])
    train_p.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'")
    train_p.add_argument("--purpose", default=None, choices=["game_state", "deck_building"])
    train_p.add_argument("--dry-run", action="store_true", help="print the param-count estimate, don't train")
    train_p.add_argument("--lr", type=float, default=None, help="default: TrainConfig's 3e-4")
    train_p.add_argument("--warmup-steps", type=int, default=None, help="default: TrainConfig's 20")
    train_p.add_argument("--weight-decay", type=float, default=None, help="default: TrainConfig's 0.1")
    train_p.add_argument("--grad-clip", type=float, default=None, help="default: TrainConfig's 1.0")

    train_embed_p = sub.add_parser("train-embed", help="contrastively pretrain the bidirectional encoder (Phase 5)")
    train_embed_p.add_argument("--tier", default="nano", choices=list(ENCODER_PRESETS), help="architecture preset")
    train_embed_p.add_argument("--steps", type=int, default=200, help="max training steps")
    train_embed_p.add_argument("--source", default="both", choices=["mtg-rules", "mtg-cards", "both"])
    train_embed_p.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'")
    train_embed_p.add_argument("--dry-run", action="store_true", help="print the param-count estimate, don't train")

    align_p = sub.add_parser("align", help="DPO post-training alignment on top of a completed pretrain run")
    align_p.add_argument("--parent-run", required=True, help="a completed gen-pretrain run id")
    align_p.add_argument("--steps", type=int, default=200, help="max training steps")
    align_p.add_argument("--source", default="both", choices=["mtg-rules", "mtg-cards", "both"])
    align_p.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'")
    align_p.add_argument("--beta", type=float, default=0.1, help="reference-deviation strength")

    ingest_symbology.build_parser_args(sub)

    export_graph_p = sub.add_parser("export-graph", help="export cards+rules into FalkorDB as three graphs")
    export_graph_p.add_argument("--recreate", action="store_true", help="wipe the graph(s) being rebuilt first for a clean rebuild")
    export_graph_p.add_argument("--graph", choices=[*GRAPH_NAMES, "all"], default="all", help="which graph(s) to (re)build")

    use = sub.add_parser("use", help="answer a question via retrieval + (once trained) a local model")
    use.add_argument("question", nargs="*")
    use.add_argument("--deck", help="path to a decklist .txt")
    use.add_argument("--format", help=f"defaults to {ask.DEFAULT_FORMAT} (the only format supported for now)")

    return ap


def run(args):
    if args.command == "data":
        if args.data_command == "pull":
            (ingest_rules if args.source == "rules" else ingest_cards).run(args)
        elif args.data_command == "view":
            cmd_data_view(args)
        else:
            print("Pass a data subcommand: pull or view.")
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "train-embed":
        cmd_train_embed(args)
    elif args.command == "align":
        cmd_align(args)
    elif args.command == "symbology":
        cmd_symbology(args)
    elif args.command == "export-graph":
        cmd_export_graph(args)
    elif args.command == "use":
        cmd_use(args)
    else:
        interactive_menu()


def _ask(prompt, default=""):
    val = input(f"{prompt}{f' [{default}]' if default else ''}: ").strip()
    return val or default


def _yes(prompt, default="n"):
    return _ask(prompt, default).lower().startswith("y")


def menu_data_pull_rules():
    file = _ask("Rules .txt path", "data/MagicCompRules.txt")
    recreate = _yes("Recreate index? (y/N)")
    ingest_rules.run(argparse.Namespace(file=file, recreate=recreate))


def menu_data_pull_cards():
    recreate = _yes("Recreate index? (y/N)")
    refresh = _yes("Re-download bulk files? (y/N)")
    no_vectors = _yes("Skip embeddings - keyword-only, fast? (y/N)")
    ingest_cards.run(argparse.Namespace(recreate=recreate, refresh=refresh, no_vectors=no_vectors))


def menu_data_view():
    lookup = _ask("Card name to look up (blank to skip)")
    masking = _ask("Card name to show self-reference masking for (blank to skip)")
    cmd_data_view(argparse.Namespace(lookup=lookup or None, show_masking=masking or None))


def menu_train():
    tier = _ask("Tier (nano/small/medium/large)", "nano")
    if _yes("Dry run only (param-count estimate, no training)? (y/N)"):
        cmd_train(argparse.Namespace(tier=tier, dry_run=True))
        return
    steps = int(_ask("Max steps", "200"))
    source = _ask("Source (mtg-rules/mtg-cards/both)", "both")
    purpose = _ask("Purpose (game_state/deck_building, blank to leave unset)")
    # lr/warmup_steps/weight_decay/grad_clip: None each, i.e. TrainConfig's own defaults - the
    # interactive menu doesn't prompt for these (use `python -m mtg_rag train --lr ...` etc.
    # directly for that), to keep this quick path quick.
    cmd_train(argparse.Namespace(
        tier=tier, steps=steps, source=source, device="auto", purpose=purpose or None, dry_run=False,
        lr=None, warmup_steps=None, weight_decay=None, grad_clip=None,
    ))


def menu_train_embed():
    tier = _ask("Tier (nano/small)", "nano")
    if _yes("Dry run only (param-count estimate, no training)? (y/N)"):
        cmd_train_embed(argparse.Namespace(tier=tier, dry_run=True))
        return
    steps = int(_ask("Max steps", "200"))
    source = _ask("Source (mtg-rules/mtg-cards/both)", "both")
    cmd_train_embed(argparse.Namespace(tier=tier, steps=steps, source=source, device="auto", dry_run=False))


def menu_align():
    parent_run = _ask("Parent gen-pretrain run id (required)")
    if not parent_run:
        print("A parent run id is required.")
        return
    steps = int(_ask("Max steps", "200"))
    source = _ask("Source (mtg-rules/mtg-cards/both)", "both")
    beta = float(_ask("Beta", "0.1"))
    cmd_align(argparse.Namespace(parent_run=parent_run, steps=steps, source=source, device="auto", beta=beta))


def menu_symbology():
    refresh = _yes("Re-download even if already cached? (y/N)")
    cmd_symbology(argparse.Namespace(refresh=refresh))


def menu_export_graph():
    recreate = _yes("Wipe the graph(s) first for a clean rebuild? (y/N)")
    graph = _ask("Which graph? (rules/cards/combined/all)", "all")
    cmd_export_graph(argparse.Namespace(recreate=recreate, graph=graph))


def menu_use():
    q = _ask("Question (blank for interactive loop)")
    fmt = _ask(f"Format (blank for default: {ask.DEFAULT_FORMAT})")
    cmd_use(argparse.Namespace(question=[q] if q else [], deck=None, format=fmt or None))


MENU = [
    ("data pull rules", menu_data_pull_rules),
    ("data pull cards", menu_data_pull_cards),
    ("data view (lookup / self-reference masking)", menu_data_view),
    ("train (pretrain a GPT)", menu_train),
    ("train-embed (contrastive encoder, Phase 5)", menu_train_embed),
    ("align (DPO post-training)", menu_align),
    ("symbology (cache Scryfall's mana/tap/loyalty symbols)", menu_symbology),
    ("export-graph (rebuild the FalkorDB graphs)", menu_export_graph),
    ("use (ask a question)", menu_use),
]


def interactive_menu():
    while True:
        print("\nMTG-GPT - pick a mode:")
        for i, (label, _) in enumerate(MENU, 1):
            print(f"  {i}) {label}")
        print("  0) quit")
        choice = input("> ").strip()
        if choice in ("0", ""):
            return
        try:
            _, fn = MENU[int(choice) - 1]
        except (ValueError, IndexError):
            print("Not a valid choice.")
            continue
        fn()


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
