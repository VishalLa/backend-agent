from __future__ import annotations

import io
from unittest.mock import patch

import pytest

from agent.confirmation import default_cli_confirmation_handler
from schema.agent_schema import ConfirmationRequest


@pytest.fixture
def confirmation_request():
    return ConfirmationRequest(
        tool_name="run_shell_command",
        tool_args={"command": "mkdir -p project"},
        call_id="call-1",
    )


def test_blank_and_invalid_answers_keep_prompting_until_yes(confirmation_request):
    with patch("agent.confirmation._read_confirmation_input", side_effect=["", "yess", " YES "]):
        with patch("agent.confirmation.console.print"):
            decision = default_cli_confirmation_handler(confirmation_request)

    assert decision.approved is True
    assert decision.reason is None


@pytest.mark.parametrize("answer", ["no", "n", " NO "])
def test_explicit_no_denies(confirmation_request, answer):
    with patch("agent.confirmation._read_confirmation_input", return_value=answer):
        with patch("agent.confirmation.console.print"):
            decision = default_cli_confirmation_handler(confirmation_request)

    assert decision.approved is False
    assert decision.reason == "declined by user"


@pytest.mark.parametrize("exception, expected_reason", [
    (EOFError, "No interactive input available"),
    (KeyboardInterrupt, "cancelled by user"),
])
def test_noninteractive_or_cancelled_prompt_fails_closed(
    confirmation_request, exception, expected_reason
):
    with patch("agent.confirmation._read_confirmation_input", side_effect=exception):
        with patch("agent.confirmation.console.print"):
            decision = default_cli_confirmation_handler(confirmation_request)

    assert decision.approved is False
    assert expected_reason in decision.reason


def test_confirmation_input_reads_from_controlling_tty():
    class FakeTTY:
        def __init__(self):
            self.written = ""

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def write(self, value):
            self.written += value

        def flush(self):
            pass

        def readline(self):
            return "yes\n"

    tty = FakeTTY()
    with patch("builtins.open", return_value=tty) as open_tty:
        from agent.confirmation import _read_confirmation_input

        answer = _read_confirmation_input("Approve? ")

    open_tty.assert_called_once_with("/dev/tty", "r+", encoding="utf-8")
    assert tty.written == "Approve? "
    assert answer == "yes\n"


def test_confirmation_input_prefers_interactive_stdin():
    stdin = io.StringIO("yes\n")
    stdin.isatty = lambda: True
    with patch("agent.confirmation.sys.stdin", stdin):
        with patch("builtins.input", return_value="yes") as read_input:
            from agent.confirmation import _read_confirmation_input

            answer = _read_confirmation_input("Approve? ")

    read_input.assert_called_once_with("Approve? ")
    assert answer == "yes"


def test_confirmation_input_fails_closed_when_stdin_and_tty_unavailable():
    stdin = io.StringIO("")
    stdin.isatty = lambda: False
    with patch("agent.confirmation.sys.stdin", stdin):
        with patch("builtins.open", side_effect=OSError("no controlling terminal")):
            from agent.confirmation import _read_confirmation_input

            with pytest.raises(EOFError, match="No controlling terminal"):
                _read_confirmation_input("Approve? ")
