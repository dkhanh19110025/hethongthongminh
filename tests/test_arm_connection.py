"""Kiểm tra giao thức tay máy bằng phản hồi UART giả. Không mở cổng hoặc cấp xung."""
import time
import unittest
from unittest.mock import Mock, patch

import traicay as app


OK = "STATUS:state=IDLE,belt=STOP,pca=OK,map=OK,drive=OK,sda=8,scl=9,addr=0x40,i2c=OK"


class ArmConnectionTests(unittest.TestCase):
    def setUp(self):
        self.conn = app.SerialConnection("FAKE", 115200)
        self.conn.is_open = True
        self.conn.send = Mock(return_value=True)
        self.enterContext(patch.multiple(
            app, serial_conn=self.conn, last_pong=time.time(), job_epoch=0,
            job={"stage": "IDLE", "note": ""}, config=dict(app.DEFAULT_CONFIG),
            add_log=Mock(), _save_json=Mock(),
            sessions={"test": {"exp": time.time() + 60, "role": "admin"}}))
        self.client = app.app.test_client()
        self.client.set_cookie("token", "test")

    def test_live_uart_does_not_mean_ready_and_stop_cannot_clear_pca_fault(self):
        app.on_esp32_message("ERROR:PCA9685 khong tra loi @0x40 (SDA=10, SCL=11)")
        app.on_esp32_message("READY")
        app.on_esp32_message("ERROR:PCA9685: kiem tra I2C va reset board")
        app.on_esp32_message("PONG")
        app.on_esp32_message("STATUS:state=IDLE,belt=STOP,pca=ERROR,map=WAIT,drive=OK")
        state = self.client.get("/api/state").get_json()
        self.assertTrue(state["esp_alive"])
        self.assertIn("SDA GPIO10, SCL GPIO11", state["arm_error"])
        self.assertNotIn("băng tải", state["arm_error"])
        self.conn.send.reset_mock()
        self.assertEqual(self.client.post("/api/stop").status_code, 200)
        for path, body in (("servo", {"id": 0, "angle": 80}), ("home", {}),
                           ("belt", {"action": "start"}), ("pca-map", {"map": list(range(6))})):
            res = self.client.post("/api/" + path, json=body)
            self.assertEqual(res.status_code, 503)
            self.assertIn("PCA9685", res.get_json()["error"])
        self.conn.send.assert_called_once_with("STOP")
        app._save_json.assert_not_called()

    def test_ready_reset_and_runtime_i2c_error(self):
        self.assertEqual(self.client.post("/api/home").status_code, 503)
        app.on_esp32_message(OK)
        self.assertFalse(self.client.get("/api/state").get_json()["arm_error"])
        res = self.client.post("/api/servo", json={"id": 0, "angle": 80})
        self.assertTrue(res.get_json()["success"])
        self.conn.send.assert_called_once_with("SERVO:1:80")
        app.on_esp32_message("ERROR:PCA9685: loi I2C, kiem tra day va reset board")
        self.assertEqual(self.client.post("/api/home").status_code, 503)
        app.on_esp32_message("READY")
        app.on_esp32_message("PONG")
        self.assertEqual(self.client.post("/api/home").status_code, 503)
        app.on_esp32_message(OK)
        self.assertEqual(self.client.post("/api/home").status_code, 200)

    def test_channel_change_requires_matching_ack(self):
        app.on_esp32_message(OK.replace("map=OK", "map=WAIT"))
        channels = [2, 1, 0, 3, 4, 5]
        for reply, status in (("ERROR:SETMAP: dung canh tay truoc", 409),
                              ("MAP_SET:0,1,2,3,4,5", 409),
                              ("MAP_SET:2,1,0,3,4,5", 200)):
            self.conn.send.side_effect = lambda _: app.on_esp32_message(reply) or True
            res = self.client.post("/api/pca-map", json={"map": channels})
            self.assertEqual(res.status_code, status)
            if status != 200:
                app._save_json.assert_not_called()
                self.assertEqual(self.client.post("/api/home").status_code, 503)
        app._save_json.assert_called_once()
        self.assertEqual(app.config["pca_map"], channels)
        self.assertFalse(app.arm_error())
        self.assertEqual(app.job["stage"], "IDLE")

    def test_unconfirmed_or_late_responses_do_not_enable_motion(self):
        app.on_esp32_message(OK, app.SerialConnection("OLD", 115200))
        self.assertEqual(self.client.post("/api/home").status_code, 503)
        app.on_esp32_message(OK)
        with patch.object(self.conn.map_ack, "wait", return_value=False):
            res = self.client.post("/api/pca-map", json={"map": [2, 1, 0, 3, 4, 5]})
            self.assertEqual(res.status_code, 504)
        app._save_json.assert_not_called()
        app.on_esp32_message("MAP_SET:2,1,0,3,4,5")
        self.assertEqual(self.client.post("/api/home").status_code, 503)
        app.on_esp32_message(OK)
        app.last_pong = 0
        self.assertEqual(self.client.post("/api/home").status_code, 503)
