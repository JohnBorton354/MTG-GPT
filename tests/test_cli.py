"""Argparse smoke tests for the unified CLI. No Elasticsearch, no torch."""
import pytest

from mtg_rag.cli import build_parser


def test_no_subcommand_leaves_command_none():
    args = build_parser().parse_args([])
    assert args.command is None


def test_data_pull_rules_parses_flags():
    args = build_parser().parse_args(["data", "pull", "rules", "--file", "data/x.txt", "--recreate"])
    assert args.command == "data"
    assert args.data_command == "pull"
    assert args.source == "rules"
    assert args.file == "data/x.txt"
    assert args.recreate is True


def test_data_pull_cards_parses_flags():
    args = build_parser().parse_args(["data", "pull", "cards", "--no-vectors"])
    assert args.source == "cards"
    assert args.no_vectors is True
    assert args.recreate is False


def test_data_view_parses_lookup_and_masking():
    args = build_parser().parse_args(["data", "view", "--lookup", "Narset"])
    assert args.data_command == "view"
    assert args.lookup == "Narset"
    assert args.show_masking is None


def test_train_subcommand_parses():
    args = build_parser().parse_args(["train"])
    assert args.command == "train"


def test_align_subcommand_requires_parent_run():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["align"])


def test_align_subcommand_parses_flags():
    args = build_parser().parse_args(["align", "--parent-run", "gen-pretrain-xyz", "--beta", "0.2"])
    assert args.command == "align"
    assert args.parent_run == "gen-pretrain-xyz"
    assert args.beta == 0.2
    assert args.source == "both"


def test_use_subcommand_parses_question_and_format():
    args = build_parser().parse_args(["use", "--format", "commander", "what", "does", "trample", "do"])
    assert args.command == "use"
    assert args.format == "commander"
    assert args.question == ["what", "does", "trample", "do"]


def test_use_subcommand_has_no_hosted_llm_flag():
    args = build_parser().parse_args(["use", "hello"])
    assert not hasattr(args, "baseline")
