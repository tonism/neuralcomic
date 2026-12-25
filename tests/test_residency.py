"""The memory check: who leaves, and when a model is allowed back."""

import unittest

from neuralcomic.residency import (
    BAND_COMMIT,
    LOW_COMMIT,
    LOW_VRAM,
    Mind,
    Room,
    Seat,
    ask_for,
    fits,
    gate_plan,
    load_ask,
    shown_peak,
    start_ask,
    plan_phases,
)


GB = 1_000_000_000


def seat(role, *, load, up=True, pinned=False, held=0, ask=0):
    return Seat(
        role=role,
        up=up,
        pinned=pinned,
        load_seconds=load,
        ask_commit=ask,
        ask_vram=0,
        held_commit=held,
        held_vram=0,
    )


class AskTests(unittest.TestCase):
    def test_a_first_mixed_model_wants_its_file_and_a_little_card(self):
        commit, vram = ask_for(8 * GB, "hybrid", 6 * GB, None)
        self.assertEqual(commit, 8 * GB)
        self.assertEqual(vram, LOW_VRAM)

    def test_a_recorded_mark_replaces_the_file_size(self):
        self.assertEqual(ask_for(8 * GB, "hybrid", 6 * GB, (3 * GB, 2 * GB)), (3 * GB, LOW_VRAM))

    def test_a_zero_card_mark_still_counts_as_commit(self):
        commit, vram = ask_for(8 * GB, "hybrid", 6 * GB, (3 * GB, 0))
        self.assertEqual(commit, 3 * GB)
        self.assertEqual(vram, LOW_VRAM)

    def test_a_gpu_high_water_raises_the_file_and_keeps_the_card_cushion(self):
        self.assertEqual(
            ask_for(13 * GB, "gpu", 6 * GB, (16 * GB, 0)),
            (16 * GB, 16 * GB + LOW_VRAM),
        )
        self.assertEqual(ask_for(13 * GB, "gpu", 20 * GB, None), (13 * GB, 13 * GB + LOW_VRAM))


class GateTests(unittest.TestCase):
    def test_the_fast_reload_leaves_first(self):
        room = Room(free_commit=2 * GB, free_vram=0, total_vram=0)
        text = seat("text", load=3.5, held=10 * GB)
        image = seat("image", load=59, held=12 * GB)
        stopped, ok = gate_plan([text, image], "music", 20 * GB, 0, room, already_up=False)
        self.assertEqual(stopped, ["text", "image"])
        self.assertTrue(ok)

    def test_a_model_that_cannot_fit_alone_is_refused(self):
        room = Room(free_commit=4 * GB, free_vram=0, total_vram=0)
        stopped, ok = gate_plan([], "music", 30 * GB, 0, room, already_up=False)
        self.assertEqual(stopped, [])
        self.assertFalse(ok)

    def test_a_full_card_fits_while_other_programs_stay_inside_the_floor(self):
        total = 6 * GB
        ask = total - LOW_VRAM
        self.assertTrue(fits(20 * GB, total, 1 * GB, ask, total, strict=False))
        self.assertTrue(fits(20 * GB, ask, 1 * GB, ask, total, strict=False))
        self.assertFalse(fits(20 * GB, ask - 1, 1 * GB, ask, total, strict=False))

    def test_a_zero_card_mark_does_not_block_a_model_that_has_already_run(self):
        commit, vram = load_ask(8 * GB, "hybrid", 6 * GB, (3 * GB, 0))
        self.assertEqual((commit, vram), (3 * GB, LOW_VRAM))
        room = Room(free_commit=20 * GB, free_vram=4 * GB, total_vram=6 * GB)
        stopped, ok = gate_plan([], "text", commit, vram, room, already_up=False)
        self.assertEqual(stopped, [])
        self.assertTrue(ok)

    def test_a_running_model_is_not_refused_for_filling_the_card(self):
        room = Room(free_commit=20 * GB, free_vram=LOW_VRAM - 1, total_vram=6 * GB)
        stopped, ok = gate_plan([], "text", 4 * GB, 0, room, already_up=True)
        self.assertEqual(stopped, [])
        self.assertTrue(ok)
        tight = Room(free_commit=LOW_COMMIT - 1, free_vram=6 * GB, total_vram=6 * GB)
        image = seat("image", load=60, held=8 * GB)
        stopped, ok = gate_plan([image], "text", 4 * GB, 0, tight, already_up=True)
        self.assertEqual(stopped, [])
        self.assertTrue(ok)
        stopped, ok = gate_plan([], "text", 15 * GB, 0, tight, already_up=True)
        self.assertEqual(stopped, [])
        self.assertTrue(ok)

    def test_mixed_story_without_a_card_mark_does_not_demand_the_whole_card(self):
        commit, vram = start_ask("text", 2 * GB, "hybrid", 6 * GB, None)
        self.assertEqual((commit, vram), (2 * GB, LOW_VRAM))
        measured = start_ask("text", 2 * GB, "hybrid", 6 * GB, (2 * GB, 1 * GB))
        self.assertEqual(measured, (2 * GB, LOW_VRAM))
        gpu = start_ask("text", 4 * GB, "gpu", 6 * GB, None)
        self.assertEqual(gpu, (4 * GB, 4 * GB + LOW_VRAM))

    def test_a_gpu_model_is_refused_on_a_card_it_does_not_fit_and_allowed_on_one_it_does(self):
        weight = 13 * GB
        peak = (16 * GB, 0)
        commit, card = start_ask("text", weight, "gpu", 6 * GB, peak)
        self.assertEqual((commit, card), (16 * GB, 16 * GB + LOW_VRAM))
        small = Room(free_commit=20 * GB, free_vram=5 * GB, total_vram=6 * GB)
        stopped, ok = gate_plan([], "text", commit, card, small, already_up=False)
        self.assertEqual(stopped, [])
        self.assertFalse(ok)
        wide = Room(free_commit=18 * GB, free_vram=18 * GB, total_vram=20 * GB)
        stopped, ok = gate_plan([], "text", commit, card, wide, already_up=False)
        self.assertEqual(stopped, [])
        self.assertTrue(ok)

    def test_mixed_music_uses_its_card_drop_instead_of_the_folder(self):
        folder = 22 * GB
        used = 11 * GB
        commit, card = start_ask("music", folder, "hybrid", 20 * GB, (0, used))
        self.assertEqual((commit, card), (used, LOW_VRAM))
        room = Room(free_commit=21 * GB, free_vram=19 * GB, total_vram=20 * GB)
        stopped, ok = gate_plan([], "music", commit, card, room, already_up=False)
        self.assertEqual(stopped, [])
        self.assertTrue(ok)
        small = Room(free_commit=21 * GB, free_vram=5 * GB, total_vram=6 * GB)
        commit, card = start_ask("music", folder, "hybrid", 6 * GB, (0, used))
        stopped, ok = gate_plan([], "music", commit, card, small, already_up=False)
        self.assertEqual(card, LOW_VRAM)
        self.assertTrue(ok)

    def test_mixed_music_without_a_card_mark_does_not_demand_the_whole_card(self):
        commit, vram = start_ask("music", 8 * GB, "hybrid", 6 * GB, None)
        self.assertEqual(vram, LOW_VRAM)
        self.assertEqual(commit, 8 * GB)
        kept, card = start_ask("music", 8 * GB, "hybrid", 6 * GB, (3 * GB, 2 * GB))
        self.assertEqual((kept, card), (3 * GB, LOW_VRAM))
        still = start_ask("image", 8 * GB, "hybrid", 6 * GB, None)
        self.assertGreater(still[1], 0)

    def test_a_shared_card_drop_is_not_demanded_from_narration_or_music(self):
        self.assertIsNone(shown_peak("voice", (0, 5 * GB)))
        self.assertIsNone(shown_peak("music", (0, 5 * GB)))
        self.assertEqual(shown_peak("image", (0, 5 * GB)), (0, 5 * GB))
        commit, vram = start_ask("voice", 2 * GB, "gpu", 6 * GB, (0, 5 * GB))
        self.assertEqual((commit, vram), (5 * GB, 5 * GB + LOW_VRAM))
        unknown, card = start_ask("voice", 0, "gpu", 6 * GB, (0, 5 * GB))
        self.assertEqual((unknown, card), (5 * GB, 5 * GB + LOW_VRAM))
        music_commit, music_card = start_ask("music", 8 * GB, "hybrid", 6 * GB, (0, 5 * GB))
        self.assertEqual(music_commit, 5 * GB)
        self.assertEqual(music_card, LOW_VRAM)

    def test_stopping_does_not_by_itself_open_the_higher_line(self):
        total = 6 * GB
        ask = total - LOW_VRAM
        # Shed just under the floor. The bytes that come back are the model's own.
        free_after = (LOW_VRAM - 1) + ask
        self.assertFalse(fits(20 * GB, free_after, 1 * GB, ask, total, strict=True))
        self.assertFalse(fits(8 * GB + LOW_COMMIT + BAND_COMMIT - 1, 0, 8 * GB, 0, 0, strict=True))


class PhasePlanTests(unittest.TestCase):
    def test_both_stay_through_the_page_and_the_fast_one_leaves_for_the_loop(self):
        total = 8 * GB
        plan = plan_phases(
            {
                "text": (4 * GB, 2 * GB, 3.5, False),
                "image": (8 * GB, 4 * GB, 59, False),
                "voice": None,
                "music": (6 * GB, 4 * GB, 25, False),
            },
            usable_commit=40 * GB,
            usable_vram=total,
            total_vram=total,
        )
        self.assertTrue(plan["keep_text"])
        self.assertTrue(plan["keep_image"])
        by_id = {item["id"]: item["roles"] for item in plan["moments"]}
        self.assertEqual(by_id["write"], ["text", "image"])
        self.assertEqual(by_id["draw"], ["text", "image"])
        self.assertEqual(by_id["score"], ["image", "music"])
        self.assertFalse(plan["moments"][-1]["over"])

    def test_a_tight_machine_gives_each_model_its_own_phase(self):
        plan = plan_phases(
            {
                "text": (4 * GB, 0, 3.5, True),
                "image": (8 * GB, 0, 59, True),
                "voice": None,
                "music": (6 * GB, 0, 25, False),
            },
            usable_commit=4 * GB + LOW_COMMIT,
            usable_vram=0,
            total_vram=0,
        )
        by_id = {item["id"]: item for item in plan["moments"]}
        self.assertEqual(by_id["write"]["roles"], ["text"])
        self.assertFalse(by_id["write"]["over"])
        self.assertEqual(by_id["draw"]["roles"], ["image"])
        self.assertTrue(by_id["draw"]["over"])
        self.assertEqual(by_id["score"]["roles"], ["music"])
        self.assertTrue(by_id["score"]["over"])

    def test_a_story_model_that_does_not_fit_marks_the_writing_phase(self):
        plan = plan_phases(
            {"text": (30 * GB, 0, 3.5, True), "image": None, "voice": None, "music": None},
            usable_commit=4 * GB,
            usable_vram=0,
            total_vram=0,
        )
        self.assertEqual(plan["moments"], [{"id": "write", "roles": ["text"], "over": True}])

    def test_narration_takes_its_own_phase_when_it_does_not_fit_beside_the_page(self):
        plan = plan_phases(
            {
                "text": (2 * GB, 2 * GB, 3.5, False),
                "image": (5 * GB, 5 * GB, 59, False),
                "voice": (4 * GB, 4 * GB, 10, False),
                "music": None,
            },
            usable_commit=40 * GB,
            usable_vram=6 * GB,
            total_vram=6 * GB,
        )
        self.assertTrue(plan["voice_after_page"])
        by_id = {item["id"]: item["roles"] for item in plan["moments"]}
        self.assertEqual(by_id["draw"], ["image"])
        self.assertEqual(by_id["speak"], ["voice"])


class MonitorTests(unittest.TestCase):
    def test_one_tight_sample_does_not_stop_a_model(self):
        mind = Mind()
        image = mind.seat("image")
        image.up = True
        image.load_seconds = 59
        image.ask_commit = GB
        room = Room(free_commit=LOW_COMMIT - 1, free_vram=0, total_vram=0)
        self.assertIsNone(mind.tick(room, "idle", 0))
        self.assertEqual(("stop", "image"), mind.tick(room, "idle", 2))

    def test_the_story_model_stays_while_the_player_is_choosing(self):
        mind = Mind()
        text = mind.seat("text")
        text.up = True
        text.pinned = True
        text.load_seconds = 3
        image = mind.seat("image")
        image.up = True
        image.load_seconds = 59
        room = Room(free_commit=LOW_COMMIT - 1, free_vram=0, total_vram=0)
        mind.tick(room, "idle", 0)
        self.assertEqual(("stop", "image"), mind.tick(room, "idle", 2))

    def test_a_preload_waits_for_two_easy_samples_and_a_resident_story_model(self):
        mind = Mind()
        text = mind.seat("text")
        text.up = False
        text.ask_commit = GB
        image = mind.seat("image")
        image.up = False
        image.ask_commit = GB
        room = Room(free_commit=40 * GB, free_vram=0, total_vram=0)
        self.assertIsNone(mind.tick(room, "draw", 0))
        self.assertIsNone(mind.tick(room, "draw", 2))
        quiet = Mind()
        text = quiet.seat("text")
        text.ask_commit = GB
        image = quiet.seat("image")
        image.ask_commit = GB
        self.assertIsNone(quiet.tick(room, "idle", 0))
        self.assertEqual(("start", "text"), quiet.tick(room, "idle", 2))
        text.up = True
        image.fit_run = 0
        self.assertIsNone(quiet.tick(room, "idle", 4))
        self.assertEqual(("start", "image"), quiet.tick(room, "idle", 6))

    def test_a_stopped_art_model_waits_out_the_cooldown_and_the_higher_line(self):
        mind = Mind()
        text = mind.seat("text")
        text.up = True
        text.ask_commit = GB
        image = mind.seat("image")
        image.up = False
        image.shed_at = 0
        image.ask_commit = 8 * GB
        easy = Room(free_commit=8 * GB + LOW_COMMIT + GB, free_vram=0, total_vram=0)
        for second in range(0, 40, 2):
            self.assertIsNone(mind.tick(easy, "idle", second))
        high = Room(free_commit=8 * GB + LOW_COMMIT + BAND_COMMIT, free_vram=0, total_vram=0)
        self.assertIsNone(mind.tick(high, "idle", 31))
        opened = None
        for second in range(32, 60, 2):
            opened = mind.tick(high, "idle", second)
            if opened:
                break
        self.assertEqual(("start", "image"), opened)

    def test_the_story_model_waits_after_the_card_work(self):
        mind = Mind()
        text = mind.seat("text")
        text.up = False
        text.ask_commit = GB
        room = Room(free_commit=40 * GB, free_vram=0, total_vram=0)
        self.assertIsNone(mind.tick(room, "idle", 5, settle_until=10))
        self.assertEqual(("start", "text"), mind.tick(room, "idle", 10, settle_until=10))


if __name__ == "__main__":
    unittest.main()
