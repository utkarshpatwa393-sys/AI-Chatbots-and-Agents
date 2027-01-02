"""Offline unit tests for the Voice Command & Intent Recognition Agent."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

AGENT_DIR = Path(__file__).resolve().parents[1]
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

import app as voice_app  # noqa: E402
from intent import parse_command  # noqa: E402
from tools import SimulatedToolRouter  # noqa: E402
from transcriber import (  # noqa: E402
    AudioTranscriptionError,
    OfflineTranscriber,
    write_synthetic_wav,
)


class VoiceCommandAssistantTests(unittest.TestCase):
    def test_reminder_relative_date_and_time_resolution(self):
        parsed = parse_command(
            "Remind me to submit my assignment tomorrow at 5 PM.",
            reference_date="2027-01-01",
        )
        self.assertEqual(parsed.intent, "create_reminder")
        self.assertFalse(parsed.needs_clarification)
        self.assertEqual(parsed.title, "Submit my assignment")
        self.assertEqual(parsed.date, "2027-01-02")
        self.assertEqual(parsed.time, "17:00")

    def test_calendar_event_note_list_and_search_tools(self):
        router = SimulatedToolRouter()

        ev = parse_command(
            "Schedule architecture review on 2027-02-10 at 10:30 AM.",
            reference_date="2027-01-01",
        )
        self.assertEqual(ev.intent, "create_calendar_event")
        res_ev = router.execute(ev)
        self.assertTrue(res_ev.executed)
        self.assertEqual(len(router.calendar_events), 1)
        self.assertEqual(router.calendar_events[0]["time"], "10:30")

        note = parse_command("Create a note about Q1 roadmap priorities.")
        self.assertEqual(note.intent, "create_note")
        res_note = router.execute(note)
        self.assertTrue(res_note.executed)

        search = parse_command("Search notes for roadmap.")
        self.assertEqual(search.intent, "search_notes")
        res_search = router.execute(search)
        self.assertEqual(len(res_search.record["matches"]), 1)

        add_item = parse_command("Add almonds to grocery list.")
        self.assertEqual(add_item.intent, "add_list_item")
        res_list = router.execute(add_item)
        self.assertTrue(res_list.executed)
        self.assertEqual(router.lists["Grocery"], ["Almonds"])

    def test_missing_arguments_trigger_clarification(self):
        parsed = parse_command("Remind me to call Priya.")
        self.assertEqual(parsed.intent, "create_reminder")
        self.assertTrue(parsed.needs_clarification)
        self.assertIn("date", parsed.missing_fields)
        self.assertIn("time", parsed.missing_fields)
        self.assertIsNotNone(parsed.clarification_prompt)

        router = SimulatedToolRouter()
        res = router.execute(parsed)
        self.assertFalse(res.executed)
        self.assertEqual(res.status, "clarification_needed")
        self.assertEqual(router.reminders, [])

    def test_unsupported_command_does_not_execute_tools(self):
        parsed = parse_command("Send a real email to professor@example.com")
        self.assertEqual(parsed.intent, "unsupported")
        self.assertFalse(parsed.needs_clarification)
        router = SimulatedToolRouter()
        res = router.execute(parsed)
        self.assertFalse(res.executed)
        self.assertEqual(res.status, "unsupported")

    def test_synthetic_wav_transcription_and_cli_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = write_synthetic_wav(
                Path(tmp) / "sample_reminder.wav",
                "Remind me to submit my assignment tomorrow at 5 PM.",
            )
            with patch.dict(os.environ, {"VOSK_MODEL_PATH": ""}):
                stt = OfflineTranscriber(model_path="")
                text = stt.transcribe(wav_path)
                self.assertEqual(text, "Remind me to submit my assignment tomorrow at 5 PM.")

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = voice_app.main(
                        [
                            "--audio",
                            str(wav_path),
                            "--model-path",
                            "",
                            "--reference-date",
                            "2027-01-01",
                            "--json",
                        ]
                    )
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["parsed"]["intent"], "create_reminder")
            self.assertEqual(out["parsed"]["date"], "2027-01-02")
            self.assertEqual(out["parsed"]["time"], "17:00")
            self.assertEqual(out["tool_result"]["status"], "executed")

    def test_invalid_or_missing_audio_raises_error(self):
        stt = OfflineTranscriber(model_path="")
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.txt"
            bad.write_text("not audio", encoding="utf-8")
            empty_wav = Path(tmp) / "empty.wav"
            empty_wav.write_bytes(b"")
            trunc_wav = Path(tmp) / "trunc.wav"
            trunc_wav.write_bytes(b"RIFF")
            with self.assertRaises(AudioTranscriptionError):
                stt.transcribe(bad)
            with self.assertRaises(AudioTranscriptionError):
                stt.transcribe(empty_wav)
            with self.assertRaises(AudioTranscriptionError):
                stt.transcribe(trunc_wav)
            with self.assertRaises(AudioTranscriptionError):
                stt.transcribe(Path(tmp) / "missing.wav")

    def test_spoken_times_dotted_meridiem_and_date_time_validation(self):
        spoken = parse_command("Remind me to call Sam tomorrow at five PM.", reference_date="2027-01-01")
        self.assertFalse(spoken.needs_clarification)
        self.assertEqual(spoken.date, "2027-01-02")
        self.assertEqual(spoken.time, "17:00")

        spoken_min = parse_command("Schedule sprint sync on 2027-02-10 at five thirty p.m.")
        self.assertFalse(spoken_min.needs_clarification)
        self.assertEqual(spoken_min.date, "2027-02-10")
        self.assertEqual(spoken_min.time, "17:30")

        dotted = parse_command("Remind me to call Sam tomorrow at 5 p.m.", reference_date="2027-01-01")
        self.assertFalse(dotted.needs_clarification)
        self.assertEqual(dotted.time, "17:00")

        for bad_cmd in (
            "Remind me to call Sam tomorrow at 13 PM.",
            "Remind me to call Sam tomorrow at 5:5 PM.",
            "Remind me to call Sam on 2027-02-30 at 5 PM.",
            "Remind me on 2027-02-10 at 10:30 AM.",
        ):
            parsed = parse_command(bad_cmd, reference_date="2027-01-01")
            self.assertTrue(parsed.needs_clarification, f"Expected clarification for: {bad_cmd}")

    def test_named_notes_list_intent_specificity_and_empty_transcript(self):
        note = parse_command("Create a note titled Project Plan: finish draft.")
        self.assertEqual(note.intent, "create_note")
        self.assertFalse(note.needs_clarification)
        self.assertEqual(note.title, "Project Plan")
        self.assertEqual(note.content, "Finish draft")

        missing_list = parse_command("Add milk to my list.")
        self.assertEqual(missing_list.intent, "add_list_item")
        self.assertTrue(missing_list.needs_clarification)
        self.assertIn("list_name", missing_list.missing_fields)

        for non_list in ("Add 2 to 3", "Add logging to the server", "Add John to the meeting"):
            parsed = parse_command(non_list)
            self.assertEqual(parsed.intent, "unsupported", f"Misclassified {non_list} as {parsed.intent}")

        router = SimulatedToolRouter()
        empty_res = router.execute(parse_command(""))
        self.assertEqual(empty_res.status, "clarification_needed")

    def test_stateful_session_and_cli_state_file_persist_notes_for_search(self):
        session = voice_app.VoiceCommandSession(reference_date="2027-01-01")
        _, _, created = session.handle(text="Create a note titled Launch Checklist: verify backups.")
        self.assertTrue(created.executed)
        _, _, searched = session.handle(text="Search notes for backups.")
        self.assertEqual(len(searched.record["matches"]), 1)
        self.assertEqual(searched.record["matches"][0]["title"], "Launch Checklist")

        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "router_state.json"
            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                rc1 = voice_app.main(
                    ["--text", "Create a note titled Sprint Goals: ship fix.", "--state-file", str(state_path), "--json"]
                )
            self.assertEqual(rc1, 0)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = voice_app.main(
                    ["--text", "Search notes for Sprint.", "--state-file", str(state_path), "--json"]
                )
            self.assertEqual(rc2, 0)
            out2 = json.loads(buf2.getvalue())
            self.assertEqual(len(out2["tool_result"]["record"]["matches"]), 1)

    def test_empty_vosk_result_falls_back_to_embedded_wav_transcript(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = write_synthetic_wav(
                Path(tmp) / "fallback.wav",
                "Add bread to grocery list.",
            )
            stt = OfflineTranscriber(model_path="")
            with patch.object(stt, "_try_vosk", return_value=""):
                self.assertEqual(stt.transcribe(wav_path), "Add bread to grocery list.")
                self.assertEqual(stt.last_backend, "wav-icmt")


if __name__ == "__main__":
    unittest.main()
