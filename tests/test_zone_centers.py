"""Kiểm tra vùng gắp bằng khung hình giả, không mở camera, UART hay ghi cơ sở dữ liệu."""
import time
import unittest
from collections import Counter
from unittest.mock import Mock, patch

import numpy as np

import traicay as app


FRAME = np.zeros((420, 640, 3), dtype=np.uint8)


def box(zone, dx=0, dy=0, cat="tao", conf=0.95):
    x, y = 320 + dx, (zone - 0.5) * 60 + dy
    return dict(x1=x - 20, x2=x + 20, y1=y - 20, y2=y + 20, cls=cat, cat=cat, conf=conf)


class ZoneTests(unittest.TestCase):
    def setUp(self):
        config = dict(app.DEFAULT_CONFIG, roi=[0, 0, 1, 1], center_radius_pct=80, settle_s=0)
        cams = {1: Mock(target=0), 2: Mock(target=-1)}
        for cam in cams.values():
            cam.get.side_effect = lambda: (FRAME, time.time())
        scenarios = {f"zone{i}_pick": [[i] * 6] for i in range(1, 8)}
        scenarios["place_tao"] = [[90] * 6]
        self.send = Mock(return_value=True)
        self.detect = Mock()
        self.enterContext(patch.multiple(
            app, config=config, cams=cams, scenarios=scenarios, model=object(),
            run_yolo=self.detect, send_to_esp32=self.send, log_fuzzy=Mock(return_value=None), add_log=Mock(),
            arm_paused=False, job={"stage": "DETECTING"}, job_epoch=0,
            stats=Counter(), serial_conn=Mock(is_open=True, board={"pca": "OK", "map": "OK"}), last_pong=time.time(),
            last_result={}, last_fuzzy={}, last_det={}, _save_json=Mock()))

    def test_each_zone_dispatches_its_own_pick(self):
        for i in range(1, 8):
            with self.subTest(zone=i):
                self.send.reset_mock()
                self.detect.return_value = [box(i)]
                app.handle_detect(app.job_epoch)
                self.assertEqual(app.job["zone"], f"zone{i}")
                self.assertEqual(app.last_result["center_hits"], 3)
                self.assertEqual(self.detect.call_count, 3)
                self.detect.reset_mock()
                self.send.assert_called_once_with("RUN:" + ",".join([str(i)] * 6) + "|90,90,90,90,90,90")

    def test_direct_apple_at_zone_two_uses_servo_five_and_dispatches_before_logging(self):
        # Mô phỏng trường hợp thực tế: servo 6 đứng yên, servo 5 đóng rồi mở.
        app.config.update(center_radius_pct=125, min_conf=0.1, use_fuzzy=False)
        app.scenarios.update(zone2_pick=[[90]*4+[52, 90], [90]*4+[180, 90]],
                             place_tao=[[90]*4+[21, 90]])
        self.detect.return_value = [box(2, dx=32, conf=0.352)]
        app.cams[2].target = 1
        app.cams[2].get.return_value = (None, 0)
        app.cams[2].get.side_effect = None
        order = []
        self.send.side_effect = lambda cmd: order.append(cmd) or True
        app.log_fuzzy.side_effect = lambda *args: order.append(args[-1]["action"])
        app.handle_detect(app.job_epoch)
        self.assertEqual(order, ["RUN:90,90,90,90,52,90|90,90,90,90,180,90|90,90,90,90,21,90", "PICK"])
        self.assertEqual(app.last_result["sampled"], 3)
        self.assertEqual(app.last_result["sampled2"], 0)
        self.assertEqual(app.last_fuzzy["action"], "REJECT")

    def test_disagreement_requires_full_vote_and_low_confidence_does_not_move(self):
        self.detect.side_effect = [[box(2, cat="chanh")]] + [[box(2)]] * 4
        app.handle_detect(app.job_epoch)
        self.assertEqual(app.last_result["sampled"], 5)
        self.assertEqual(app.job["cat"], "tao")
        self.send.reset_mock()
        self.detect.side_effect = None
        self.detect.return_value = [box(2, conf=0.25)]
        app.config["min_conf"] = 0.4
        app.handle_detect(app.job_epoch)
        self.assertEqual(app.job["stage"], "TRACKING")
        self.send.assert_not_called()

    def test_direct_mode_waits_for_missing_place_or_faulty_board(self):
        self.detect.return_value = [box(2, cat="chanh")]
        app.handle_detect(app.job_epoch)
        self.assertEqual(app.job["stage"], "WAITING")
        self.assertIn("thả Chanh", app.job["note"])
        self.assertEqual(app.log_fuzzy.call_args.args[-1]["action"], "WAIT")
        self.detect.return_value = [box(2)]
        app.serial_conn.board["pca"] = "ERROR"
        app.handle_detect(app.job_epoch)
        self.assertIn("PCA9685", app.job["note"])
        self.send.assert_not_called()

    def test_circle_and_roi_scaling(self):
        centers = app.zone_centers(FRAME.shape)
        self.assertEqual(len(centers), 7)
        self.assertTrue(app.zone_of(box(1, 24), centers)["inside"])
        self.assertFalse(app.zone_of(box(1, 20, 20), centers)["inside"])
        self.assertFalse(app.zone_of(box(1, 0, 30), centers)["inside"])
        app.config.update(roi=[0.1, 0.2, 0.5, 0.5], center_radius_pct=60)
        self.assertEqual(app.zone_centers(FRAME.shape)[0][:3], (224, 99, 9))

    def test_no_pick_outside_circle_or_split_between_zones(self):
        for fuzzy in (False, True):
            app.config["use_fuzzy"] = fuzzy
            for frames in ([box(4, 25)] * 5, [box(1), box(1), box(2), box(2), box(3)]):
                self.detect.side_effect = [[b] for b in frames]
                app.handle_detect(app.job_epoch)
                self.assertFalse(app.last_result["centered"])
                self.assertEqual(app.last_result["cat_label"], "Táo")
                self.assertEqual(app.job["stage"], "TRACKING")
                self.assertEqual(app.last_fuzzy["action"], "REJECT")
                self.send.assert_not_called()

    def test_three_hits_in_one_zone_count_and_test_button_never_moves_arm(self):
        distractor = box(5, dx=60, cat="chanh", conf=0.99)
        self.detect.side_effect = [[distractor, box(3)]] * 3 + [[distractor]] * 2
        with app.app.test_request_context():
            result = app.api_test_detect().get_json()
        self.assertEqual((result["zone"], result["center_hits"], result["cat"]), ("zone3", 3, "tao"))
        self.assertTrue(result["centered"])
        self.send.assert_not_called()

    def test_camera_two_cannot_trigger_a_pick(self):
        app.cams[2].target = 1
        self.detect.side_effect = lambda _, slot: [box(2)] if slot == 2 else []
        app.handle_detect(app.job_epoch)
        self.assertFalse(app.last_result["ok"])
        self.send.assert_not_called()

    def test_auto_tracks_until_near_then_picks_once_without_live_preview(self):
        app.reset_job()
        app.config.update(center_radius_pct=100, live_detect=False)
        self.detect.side_effect = [[]] * 5 + [[box(2, dx=45)]] * 15 + [[box(2, dx=25)]] * 5
        with patch.object(app.threading, "Thread") as worker:
            app.on_esp32_message("DETECT")
            app.on_esp32_message("DETECT")
            worker.assert_called_once()
            worker.call_args.kwargs["target"](*worker.call_args.kwargs["args"])
            app.on_esp32_message("DETECT")
            worker.assert_called_once()
        self.send.assert_called_once_with("RUN:2,2,2,2,2,2|90,90,90,90,90,90")
        self.assertEqual(app.job["stage"], "RUN_ALL")

    def test_zone_two_at_observed_distance_and_boundary(self):
        app.config.update(roi=[0.09, 0.177, 0.86, 0.756], center_radius_pct=100)
        centers = app.zone_centers((480, 640, 3))
        x, y, radius, _ = centers[1]
        self.assertAlmostEqual(radius, 25.86, places=2)
        for dx in (20.6, 20.7, 21.0, 25.0):
            p = app.zone_of(box(2, x - 320 + dx, y - 90), centers)
            self.assertTrue(p["inside"])
            self.assertEqual(p["id"], "zone2")
        self.assertFalse(app.zone_of(box(2, x - 320 + 30, y - 90), centers)["inside"])
        self.assertFalse(app.zone_of(box(2, x - 320, y - 90 + radius), centers)["inside"])

    def test_expansion_keeps_taught_centers_and_one_vote_per_frame(self):
        app.config["center_radius_pct"] = 100
        old = app.zone_centers(FRAME.shape)
        app.config["center_radius_pct"] = 125
        new = app.zone_centers(FRAME.shape)
        self.assertEqual([c[:2] for c in old], [c[:2] for c in new])
        for i in range(1, 8):
            b = box(i, dx=36)
            self.assertFalse(app.zone_of(b, old)["inside"])
            self.assertTrue(app.zone_of(b, new)["inside"])
            self.assertFalse(app.zone_of(box(i, dx=38), new)["inside"])
        # Cả hai vòng đều phủ điểm này, mỗi khung chỉ tính cho vùng gần nhất.
        self.detect.side_effect = [[box(3, dx=12, dy=29)]] * 3 + [[box(4, dx=12, dy=-29)]] * 2
        result = app.run_detection()
        self.assertEqual((result["zone"], result["center_hits"], result["centered"]), ("zone3", 3, True))
        self.assertFalse(app.zone_of(box(1, dy=-31), new)["inside"])
        self.assertFalse(app.zone_of(box(7, dy=31), new)["inside"])

    def test_expanded_radius_matches_live_table_and_detection(self):
        app.config["center_radius_pct"] = 125
        b = box(5, dx=35)
        app.last_det[1] = dict(boxes=[b], shape=FRAME.shape, ts=time.time())
        app.last_det[2] = dict(boxes=[])
        live = app.live_detections({"1": {"open": 0}, "2": {"open": None}})[0]["position"]
        self.detect.return_value = [b]
        result = app.run_detection()
        self.assertEqual((live["inside"], live["radius_px"]), (True, 37.5))
        self.assertEqual((result["centered"], result["radius_px"], result["zone"]),
                         (True, live["radius_px"], live["id"]))
        app.config.update(roi=[0.45, 0, 0.05, 1], center_radius_pct=150)
        self.assertEqual(app.zone_centers(FRAME.shape)[0][2], 16)

    def test_timeout_stop_pause_and_teaching_cancel_tracking(self):
        for cancel in (lambda: app.on_esp32_message("ERROR:Detection timeout"),
                       lambda: app.on_esp32_message("STATE:IDLE"),
                       lambda: app.set_pause(True), app.pause_for_teaching):
            app.arm_paused = False
            app.set_job("TRACKING")
            epoch = app.job_epoch
            cancel()
            app.track_held_object(epoch)
            self.send.assert_not_called()
            self.detect.assert_not_called()

    def test_unpause_starts_one_new_detection_only_when_holding(self):
        app.reset_job()
        app.arm_paused = True
        app.config["auto_skip_s"] = 1
        with patch.object(app.threading, "Thread") as worker:
            app.on_esp32_message("DETECT")
            app.on_esp32_message("DETECT")
            app.on_esp32_message("ERROR:Detection timeout - belt remains stopped")
            self.assertEqual(app.job["stage"], "WAITING")
            with app.app.test_request_context(json={"action": "start"}):
                for fn in (app.api_skip, app.api_belt, app.api_retry_pick,
                           lambda: app.api_scn_play("zone1_pick")):
                    self.assertEqual(app.app.make_response(fn()).status_code, 409)
            worker.assert_not_called()
            app.set_pause(False)
            app.set_pause(False)
            self.assertEqual(app.job["stage"], "DETECTING")
            worker.assert_called_once()
        self.send.assert_not_called()

    def test_missing_or_unusable_script_never_releases_the_belt(self):
        self.detect.return_value = [box(1)]
        app.config["auto_skip_s"] = 1
        with patch.object(app.threading, "Thread") as worker:
            for pick, place in (([], [[90]*6]), ([[1]*6], []), ([[90]*6], [[90]*6]),
                                ([[30]*5], [[90]*6]), ([[1]*4+[90, 80]], [[90]*6])):
                app.scenarios.update(zone1_pick=pick, place_tao=place)
                app.handle_detect(app.job_epoch)
                self.assertEqual(app.job["stage"], "WAITING")
                self.send.assert_not_called()
            worker.assert_not_called()

    def test_retry_after_teaching_rechecks_camera_and_finishes_both_phases(self):
        app.config["merge_phases"] = False
        app.scenarios["place_tao"] = []
        self.detect.return_value = [box(1)]
        app.handle_detect(app.job_epoch)
        self.assertEqual(app.job["stage"], "WAITING")
        app.scenarios["place_tao"] = [[90]*6]
        self.send.assert_not_called()
        self.detect.return_value = [box(2)]
        with app.app.test_request_context(), patch.object(app.threading, "Thread") as worker:
            self.assertTrue(app.api_retry_pick().get_json()["success"])
            worker.return_value.start.assert_called_once()
            self.assertEqual(app.app.make_response(app.api_retry_pick()).status_code, 409)
            worker.call_args.kwargs["target"](*worker.call_args.kwargs["args"])
        self.send.assert_called_once_with("RUNHOLD:2,2,2,2,2,2")
        app.scenarios["place_tao"] = []
        app.on_esp32_message("DONE")
        self.assertEqual(app.job["stage"], "PHASE2")
        self.send.assert_called_with("RUN:90,90,90,90,90,90")
        self.assertEqual(app.stats["total"], 0)
        app.on_esp32_message("DONE")
        self.assertEqual(app.job["stage"], "IDLE")
        self.assertEqual(app.stats["total"], 1)
        self.assertEqual(self.send.call_count, 2)

    def test_pause_during_detection_cancels_old_result_without_releasing(self):
        epoch = app.job_epoch
        app.set_pause(True)
        app.handle_detect(epoch)
        self.assertEqual(app.job["stage"], "WAITING")
        self.send.assert_not_called()

    def test_table_distinguishes_secondary_camera_and_drops_stale_frames(self):
        cameras = {"1": {"open": 0}, "2": {"open": 1}}
        now = time.time()
        for slot in (1, 2):
            app.last_det[slot] = dict(boxes=[box(6)], shape=FRAME.shape, ts=now)
        a, b = app.live_detections(cameras)
        self.assertEqual(a["position"]["index"], 6)
        self.assertIsNone(b["position"])
        app.last_det[1]["ts"] -= 2
        cameras["2"]["open"] = None
        self.assertEqual(app.live_detections(cameras), [])

    def test_radius_config_validation_and_save(self):
        for pct in (0, 9, 151, "80", True, None, 10, 45, 100, 125, 150):
            with app.app.test_request_context(json={"center_radius_pct": pct}):
                res = app.app.make_response(app.api_config())
                if pct in (10, 45, 100, 125, 150):
                    self.assertEqual(res.status_code, 200)
                    self.assertEqual(app.config["center_radius_pct"], pct)
                    app._save_json.assert_called_once_with(app.CONFIG_FILE, app.config)
                else:
                    self.assertEqual(res.status_code, 400)
                    app._save_json.assert_not_called()
                app._save_json.reset_mock()
