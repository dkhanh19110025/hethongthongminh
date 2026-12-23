/*
 * robot_teaching_web.ino  -  ESP32-S3 | Robot phan loai trai cay (tao / chanh / khong phai qua)
 *
 * Phan cung:
 *   PCA9685 (0x40)  SDA=GPIO8 SCL=GPIO9 -> CA 6 servo (Base, Shoulder, Elbow, Wrist, Gripper, Tool Rotate)
 *       Moi servo cam vao KENH CH0..CH15 BAT KY; doi kenh ngay tren web (lenh SETMAP), khong can sua/nap lai Arduino.
 *   BTS7960         RPWM=GPIO2  LPWM=GPIO4   (R_EN/L_EN noi 5V)
 *   Encoder bang tai A=GPIO5  B=GPIO6  (JGB37-545, 330 xung/vong truc ra)
 *   Cam bien LM393  GPIO19 (LOW = co vat)
 *   UART qua USB (CH343) 115200, USB CDC On Boot = Disabled (GPIO19 dung cho LM393)
 *
 * Dac diem:
 *   - Cho SETMAP va lenh dieu khien, khong tu chay khi khoi dong. STOP dung ca tay va bang tai.
 *   - Bang kenh PCA chinh duoc luc chay (SETMAP), nhung se ve mac dinh khi board khoi dong lai;
 *     server traicay.py luu bang kenh va tu gui lai moi khi ket noi / khi board bao READY.
 *
 * Giao thuc (moi lenh 1 dong, ket thuc bang ky tu xuong dong):
 *   ESP32 -> PC : READY, STATE:<..>, SENSOR:BLOCK|CLEAR, DETECT, DONE, RUN_START:n, RUN_END, STEP:i/n,
 *                 POS:a,b,c,d,e,f, MAP:.., PONG, LOG:<..>, ERROR:<..>, ...
 *   PC -> ESP32 : PING (moi 2s; mat > 6s thi ESP32 dung bang tai, bao LINK_LOST) | SERVO:<1..6>:<goc> | HOME | SETHOME:a,b,c,d,e,f|ms | GETHOME | GETPOS
 *                 RUN:<b1>|<b2>|.. | RUNHOLD:<..> | STOP | PAUSE_ARM | NO_DETECT | RELEASE_OBJECT
 *                 SETMAP:c0,c1,c2,c3,c4,c5 | GETMAP     (servo 1..6 -> kenh PCA 0..15, khong trung nhau)
 *                 BELT:START|STOP|DIR:FWD|REV|SPEED:<0..100>|DUTY:<0..255>|STATUS|PID:kp,ki,kd
 *                 CONVEYOR:ON|OFF | SETSPEED:<steps>:<ms> | SETPAUSE:<ms> | SETCONTINUOUS:on|off | STATUS
 *   Moi buoc kich ban: "b,s,e,w,t,g" (6 goc 0..180).
 */

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include "driver/pulse_cnt.h"

// ============================== CHAN / PHAN CUNG ==============================
#define SDA_PIN          8
#define SCL_PIN          9
#define PCA_ADDR         0x40

#define BTS_RPWM_PIN     2
#define BTS_LPWM_PIN     4
#define BTS_FREQ_HZ      5000
#define BTS_BITS         8
#define BTS_DUTY_MAX     240      // tran duty khi toc do = 100%

#define ENC_A_PIN        5
#define ENC_B_PIN        6
#define ENC_PPR          330      // so canh len cua A tren mot vong truc ra, B xac dinh chieu

#define SENSOR_PIN       19
#define SENSOR_ACTIVE    LOW      // LM393 active-LOW

#if (SENSOR_PIN == 19 || SENSOR_PIN == 20) && (ARDUINO_USB_CDC_ON_BOOT || ARDUINO_USB_MSC_ON_BOOT || ARDUINO_USB_DFU_ON_BOOT)
#error "GPIO19/20 used by USB. Use UART (CH343) and disable USB CDC/MSC/DFU On Boot, or rewire LM393 and change SENSOR_PIN."
#endif

#define SERVO_FREQ       50
#define SERVO_COUNT      6
#define MAX_STEPS        30

// ============================== CAU HINH SERVO ==============================
Adafruit_PWMServoDriver pwm(PCA_ADDR);
bool pcaReady = false;
String pcaFault;
bool mapReady = false;
bool servosActive = false;
const char* SERVO_NAMES[SERVO_COUNT] = {"Base", "Shoulder", "Elbow", "Wrist", "Gripper", "Tool Rotate"};

// Loai servo theo tung khop:
//   [0] Base        : 35kg Digital Servo (500..2500 us)
//   [1] Shoulder    : MG996R (tim)       (550..2400 us)
//   [2] Elbow       : MG996R (tim)       (550..2400 us)
//   [3] Wrist       : MG996R (tim)       (550..2400 us)
//   [4] Gripper     : kenh CH4 mac dinh  (550..2400 us)
//   [5] Tool Rotate : kenh CH5 mac dinh  (550..2400 us)
uint8_t  pcaChannel[SERVO_COUNT] = {0, 1, 2, 3, 4, 5};      // servo i -> kenh PCA; doi bang SETMAP
uint16_t servoMinUs[SERVO_COUNT] = {500, 550, 550, 550, 550, 550};
uint16_t servoMaxUs[SERVO_COUNT] = {2500, 2400, 2400, 2400, 2400, 2400};
uint8_t  servoMinDeg[SERVO_COUNT] = {0, 0, 0, 0, 0, 0};     // gioi han goc an toan (thu hep Gripper neu bi kich co khi)
uint8_t  servoMaxDeg[SERVO_COUNT] = {180, 180, 180, 180, 180, 180};

float    actualAngles[SERVO_COUNT] = {77, 77, 100, 78, 90, 90};
uint16_t homeAngles[SERVO_COUNT]   = {77, 77, 100, 78, 90, 90};
uint16_t homeDelayMs = 0;                       // luu lai de GETHOME, chi chay dong thoi

// Toc do toi da (do/giay): Base 35kg giam de tranh giat quan tinh; Shoulder/Elbow mang tai nang; MG995R tranh vuot lo
const float JOINT_MAX_DPS[SERVO_COUNT] = {60.0f, 40.0f, 45.0f, 65.0f, 75.0f, 55.0f};
const uint16_t MIN_MOVE_MS = 320;
uint8_t  smoothSteps = 18;                      // so mau toi thieu cho moi chuyen dong
uint8_t  smoothDelay = 20;                      // chu ky cap nhat quy dao (ms)
uint16_t stepPauseDelay = 120;                  // nghi giua 2 buoc kich ban (ms)
bool     continuousMode = false;                // true: khong nghi giua cac buoc

// ============================== TRANG THAI HE THONG ==============================
enum SystemState { ST_IDLE, ST_DETECTING, ST_RUNNING, ST_WAIT_PHASE2 };
SystemState sysState = ST_IDLE;

bool beltRequested = false;              // chi BELT:START moi cho phep tu chay lai sau khi xu ly vat
bool beltReady = false;
bool lastSensorState = HIGH;
bool sensorLowActive = false;
bool sensorBlockHandled = false;
uint32_t sensorLowSinceMs = 0;
uint32_t sensorTriggerMs = 0;
bool noDetectPending = false;
bool detectionTimeoutReported = false;
uint32_t beltResumeAtMs = 0;              // != 0: bat lai belt sau thoi diem nay
const uint32_t SENSOR_DEBOUNCE_MS = 80;
const uint32_t HOLD_MIN_MS = 2000;        // giu belt toi thieu truoc khi nhan NO_DETECT
// ---- Giam sat ket noi PC: server gui PING moi 2 giay; mat > LINK_TIMEOUT_MS thi dung bang tai ----
const uint32_t LINK_TIMEOUT_MS = 6000;
uint32_t lastRxMs = 0;
bool linkSeen = false;                    // da nhan it nhat 1 dong tu PC
bool linkLost = false;
const uint32_t DETECT_TIMEOUT_MS = 45000;   // > thoi gian nhan dien toi da cua server (3 lan thu x 3 lan VERIFY ~ 35 giay)

// ---- Chuyen dong (non-blocking) ----
struct Motion {
  bool active;
  float start[SERVO_COUNT], diff[SERVO_COUNT];
  uint16_t steps, idx;
  uint16_t target[SERVO_COUNT];
  uint32_t nextMs;
} mo = {};

// ---- Kich ban ----
uint16_t seq[MAX_STEPS][SERVO_COUNT];
uint8_t  seqCount = 0, seqIdx = 0;
enum RunPhase { R_IDLE, R_MOVE, R_PAUSE };
RunPhase rphase = R_IDLE;
bool     runReport = false;               // true: kich ban that (RUN/RUNHOLD) -> bao DONE, dieu khien belt
bool     runHold = false;                 // RUNHOLD: xong pha 1 thi giu belt cho pha 2
uint32_t pauseUntilMs = 0;

// ============================== BELT ==============================
enum BeltState : uint8_t { BELT_STOP = 0, BELT_FWD = 1, BELT_REV = 2 };
struct Belt {
  BeltState state = BELT_STOP, direction = BELT_FWD;
  uint8_t targetDuty = 0, currentDuty = 0, manualDuty = 0;
  float targetRPM = 36.0f, currentRPM = 0.0f; // 60% tren web, 100% = 60 RPM
  float kp = 1.5f, ki = 0.2f, kd = 0.0f, integral = 0, lastErr = 0;
  bool usePID = true;
  uint32_t lastRampMs = 0, lastPidMs = 0, lastRpmMs = 0, stoppedMs = 0, stallStartMs = 0;
  int lastRaw = 0;
  bool stalled = false;
} belt;
pcnt_unit_handle_t encoder = nullptr;
const uint8_t  RAMP_STEP = 5;
const uint16_t RAMP_MS = 20, PID_MS = 100, RPM_MS = 200, STALL_MS = 1500;
const uint32_t DIR_DEADTIME_MS = 800;

// ============================== TIEN ICH ==============================
static void sendMsg(const String& m) { Serial.println(m); }
static void logMsg(const String& m)  { Serial.println("LOG:" + m); }
static void errorMsg(const String& m){ Serial.println("ERROR:" + m); }

// Tu choi lenh thieu/loi, tranh bien chuoi rac thanh goc 0 do.
static bool parseNumber(const String& s, uint16_t limit, uint16_t& out) {
  if (!s.length()) return false;
  uint32_t value = 0;
  for (size_t i = 0; i < s.length(); i++) {
    if (s[i] < '0' || s[i] > '9') return false;
    value = value * 10 + (s[i] - '0');
    if (value > limit) return false;
  }
  out = value;
  return true;
}

static bool parseSix(const String& s, uint16_t limit, uint16_t out[SERVO_COUNT]) {
  int pos = 0;
  for (int i = 0; i < SERVO_COUNT; i++) {
    int comma = s.indexOf(',', pos);
    if ((comma < 0) != (i == SERVO_COUNT - 1)) return false;
    String field = comma < 0 ? s.substring(pos) : s.substring(pos, comma);
    field.trim();
    if (!parseNumber(field, limit, out[i])) return false;
    pos = comma + 1;
  }
  return true;
}

static inline float sCurve(float t) { return t * t * t * (t * (6.0f * t - 15.0f) + 10.0f); }
static inline bool scriptBusy() { return rphase != R_IDLE && runReport; }

// ============================== SERVO ==============================
static uint16_t usToTicks(uint32_t us) { return (uint16_t)roundf(us * 4096.0f / (1000000.0f / SERVO_FREQ)); }

static uint32_t angleToUs(int angle, uint8_t id) {
  angle = constrain(angle, servoMinDeg[id], servoMaxDeg[id]);
  return map(angle, 0, 180, servoMinUs[id], servoMaxUs[id]);
}

static void cmdStop();

static bool writePwm(uint8_t channel, uint16_t ticks) {
  if (!pcaReady) return false;
  if (pwm.setPWM(channel, 0, ticks) == 0) return true;
  pcaReady = false;
  mapReady = false;
  pcaFault = "WRITE";
  cmdStop();
  errorMsg("PCA9685: loi I2C, kiem tra day va reset board");
  return false;
}

static void writeServo(uint8_t id, float angle) {
  if (id >= SERVO_COUNT) return;
  writePwm(pcaChannel[id], usToTicks(angleToUs((int)(angle + 0.5f), id)));
}

static void writeAllServosAtActual() {
  for (uint8_t i = 0; i < SERVO_COUNT; i++) writeServo(i, actualAngles[i]);
}

// ============================== CHUYEN DONG MUOT ==============================
static uint16_t computeSteps(const float diff[SERVO_COUNT]) {
  float needMs = MIN_MOVE_MS;
  for (uint8_t i = 0; i < SERVO_COUNT; i++) {
    // Dao ham lon nhat cua sCurve la 1.875. Khong cat ngan thoi gian khi goc di chuyen lon.
    float ms = 1.875f * fabsf(diff[i]) * 1000.0f / JOINT_MAX_DPS[i];
    if (ms > needMs) needMs = ms;
  }
  uint16_t bySpeed = (uint16_t)ceilf(needMs / smoothDelay);
  return max<uint16_t>(bySpeed, smoothSteps);
}

// Dat muc tieu moi; tat ca khop toi cung luc (cung quy dao S-curve).
static void motionStart(const uint16_t tgt[SERVO_COUNT]) {
  if (!servosActive) {
    writeAllServosAtActual();  // Chi cap xung sau lenh dieu khien dau tien, ke ca HOME trung goc.
    if (!pcaReady) return;
    servosActive = true;
  }
  bool any = false;
  for (uint8_t i = 0; i < SERVO_COUNT; i++) {
    uint16_t t = constrain(tgt[i], (uint16_t)servoMinDeg[i], (uint16_t)servoMaxDeg[i]);
    mo.target[i] = t;
    mo.start[i] = actualAngles[i];
    mo.diff[i] = (float)t - mo.start[i];
    if (fabsf(mo.diff[i]) >= 0.5f) any = true;
  }
  if (!any) { mo.active = false; return; }
  mo.steps = computeSteps(mo.diff);
  mo.idx = 0;
  mo.nextMs = millis() + smoothDelay;
  mo.active = true;
}

static void motionTick() {
  if (!mo.active) return;
  uint32_t now = millis();
  if ((int32_t)(now - mo.nextMs) < 0) return;
  mo.idx++;
  if (mo.idx >= mo.steps) {                       // buoc cuoi: dat chinh xac goc dich
    for (uint8_t i = 0; i < SERVO_COUNT; i++) { actualAngles[i] = mo.target[i]; writeServo(i, actualAngles[i]); }
    mo.active = false;
    return;
  }
  float e = sCurve((float)mo.idx / (float)mo.steps);
  for (uint8_t i = 0; i < SERVO_COUNT; i++) {
    actualAngles[i] = mo.start[i] + mo.diff[i] * e;
    writeServo(i, actualAngles[i]);
  }
  mo.nextMs = now + smoothDelay;
}

// ============================== BELT ==============================
static inline void beltWrite(uint8_t r, uint8_t l) { ledcWrite(BTS_RPWM_PIN, r); ledcWrite(BTS_LPWM_PIN, l); }

static bool beltSetup() {
  if (!ledcAttach(BTS_RPWM_PIN, BTS_FREQ_HZ, BTS_BITS) ||
      !ledcAttach(BTS_LPWM_PIN, BTS_FREQ_HZ, BTS_BITS)) return false;
  beltWrite(0, 0);

  // X1: dem canh len cua A, dao dau theo B. PCNT tu ve 0 tai gioi han nen can bu tran.
  pcnt_unit_config_t unit = {};
  unit.high_limit = 32767;
  unit.low_limit = -32767;
  unit.flags.accum_count = true;
  pcnt_chan_config_t pins = {};
  pins.edge_gpio_num = ENC_A_PIN;
  pins.level_gpio_num = ENC_B_PIN;
  pcnt_channel_handle_t channel = nullptr;
  return pcnt_new_unit(&unit, &encoder) == ESP_OK &&
         pcnt_new_channel(encoder, &pins, &channel) == ESP_OK &&
         pcnt_channel_set_edge_action(channel, PCNT_CHANNEL_EDGE_ACTION_INCREASE, PCNT_CHANNEL_EDGE_ACTION_HOLD) == ESP_OK &&
         pcnt_channel_set_level_action(channel, PCNT_CHANNEL_LEVEL_ACTION_KEEP, PCNT_CHANNEL_LEVEL_ACTION_INVERSE) == ESP_OK &&
         pcnt_unit_add_watch_point(encoder, unit.high_limit) == ESP_OK &&
         pcnt_unit_add_watch_point(encoder, unit.low_limit) == ESP_OK &&
         pcnt_unit_enable(encoder) == ESP_OK &&
         pcnt_unit_clear_count(encoder) == ESP_OK &&
         pcnt_unit_start(encoder) == ESP_OK;
}

// Tam dung do cam bien/kich ban van giu yeu cau chay. Dung tay hoac loi thi huy luon yeu cau.
static void stopBelt(bool cancelResume) {
  if (cancelResume) beltRequested = false;
  beltResumeAtMs = 0;
  if (belt.state != BELT_STOP) belt.stoppedMs = millis();
  belt.state = BELT_STOP;
  belt.currentDuty = belt.targetDuty = 0;
  belt.integral = belt.lastErr = 0;
  belt.stallStartMs = 0;
  if (beltReady) beltWrite(0, 0);
}

static void startBelt() {
  if (!beltReady || !pcaReady || !mapReady) { errorMsg("BELT: kiem tra PWM, encoder, PCA9685 va SETMAP"); return; }
  if (sysState != ST_IDLE || linkLost) { errorMsg("BELT: dang xu ly vat hoac mat ket noi"); return; }
  if (belt.state != BELT_STOP) return;
  beltRequested = true;
  beltResumeAtMs = 0;
  belt.stalled = false;
  belt.state = belt.direction;
  belt.targetDuty = belt.usePID ? (uint8_t)(BTS_DUTY_MAX * belt.targetRPM / 100.0f) : belt.manualDuty;
}

static void beltReadRpm() {
  uint32_t now = millis();
  if (now - belt.lastRpmMs < RPM_MS) return;
  int raw = 0;
  if (pcnt_unit_get_count(encoder, &raw) != ESP_OK) {
    stopBelt(true);
    beltReady = false;
    errorMsg("Encoder: loi doc PCNT, kiem tra va reset board");
    return;
  }
  int32_t d = (int32_t)((uint32_t)raw - (uint32_t)belt.lastRaw);
  belt.lastRaw = raw;
  uint32_t dt = max<uint32_t>(1, now - belt.lastRpmMs);
  belt.currentRPM = ((float)d / ENC_PPR) * (60000.0f / dt);
  belt.lastRpmMs = now;
}

static void beltPid() {
  uint32_t now = millis();
  if (now - belt.lastPidMs < PID_MS) return;
  belt.lastPidMs = now;
  if (!belt.usePID || belt.state == BELT_STOP) return;
  if (belt.targetRPM <= 0.0f) { belt.targetDuty = 0; belt.integral = 0; return; }
  float ff = BTS_DUTY_MAX * (belt.targetRPM / 100.0f);               // tien nghiem tuyen tinh
  float meas = fabsf(belt.currentRPM);
  float err = belt.targetRPM - meas;
  belt.integral = constrain(belt.integral + err, -300.0f, 300.0f);
  float corr = belt.kp * err * 0.5f + belt.ki * belt.integral * 0.5f + belt.kd * (err - belt.lastErr);
  belt.lastErr = err;
  corr = constrain(corr, -40.0f, 40.0f);          // gioi han hieu chinh: encoder hong cung khong tang het cong suat
  belt.targetDuty = (uint8_t)constrain((int)(ff + corr), 0, BTS_DUTY_MAX);
}

static void beltRampApply() {
  uint32_t now = millis();
  if (now - belt.lastRampMs >= RAMP_MS) {
    belt.lastRampMs = now;
    uint8_t tgt = (belt.state == BELT_STOP) ? 0 : belt.targetDuty;
    if (belt.currentDuty < tgt) belt.currentDuty = (uint8_t)min<int>(tgt, belt.currentDuty + RAMP_STEP);
    else if (belt.currentDuty > tgt) belt.currentDuty = (uint8_t)max<int>(tgt, belt.currentDuty - RAMP_STEP);
  }
  if (belt.state == BELT_FWD) beltWrite(belt.currentDuty, 0);
  else if (belt.state == BELT_REV) beltWrite(0, belt.currentDuty);
  else beltWrite(0, 0);
}

static void beltStallCheck() {
  uint32_t now = millis();
  if (belt.state == BELT_STOP) return;
  if (belt.currentDuty < 50 || belt.currentRPM != 0) { belt.stallStartMs = 0; return; }
  if (belt.stallStartMs == 0) { belt.stallStartMs = now; return; }
  if (now - belt.stallStartMs >= STALL_MS) {
    belt.stalled = true;
    stopBelt(true);
    errorMsg("Belt STALL: khong co xung encoder, da dung bang tai");
  }
}

static void beltUpdate() {
  if (!beltReady) return;
  beltReadRpm();
  if (belt.state == BELT_STOP) return;
  beltPid();
  beltRampApply();
  beltStallCheck();
}

static String beltStatus() {
  const char* st = belt.state == BELT_FWD ? "FWD" : belt.state == BELT_REV ? "REV" : "STOPPED";
  return String("BELT_STATUS:rpm=") + String(belt.currentRPM, 1) + ",duty=" + belt.currentDuty +
         ",target_duty=" + belt.targetDuty + ",state=" + st + ",target_rpm=" + String(belt.targetRPM, 1) +
         ",pid=" + String(belt.kp, 2) + "," + String(belt.ki, 2) + "," + String(belt.kd, 2) +
         ",stalled=" + (belt.stalled ? "1" : "0") + ",count=" + belt.lastRaw;
}

// ============================== KICH BAN ==============================
static void beginStep();

static void finishRun() {
  rphase = R_IDLE;
  if (!runReport) return;
  logMsg("Sequence complete");
  sendMsg("DONE");
  sendMsg("RUN_END");
  if (runHold) {
    // Pha 1 xong: giu belt dung (vat dang o tren kep) cho den khi nhan RUN pha 2
    runHold = false;
    sysState = ST_WAIT_PHASE2;
    sendMsg("STATE:WAIT_PHASE2");
  } else {
    sysState = ST_IDLE;
    sendMsg("STATE:IDLE");
    if (beltRequested) beltResumeAtMs = millis() + 200;
  }
  runReport = false;
}

static void beginStep() {
  if (seqIdx >= seqCount) { finishRun(); return; }
  if (runReport) {
    sendMsg("STEP:" + String(seqIdx + 1) + "/" + String(seqCount));
    logMsg("Step " + String(seqIdx + 1) + "/" + String(seqCount));
  }
  rphase = R_MOVE;
  motionStart(seq[seqIdx]);
}

static void afterStep() {
  seqIdx++;
  if (seqIdx < seqCount && !continuousMode) { rphase = R_PAUSE; pauseUntilMs = millis() + stepPauseDelay; }
  else beginStep();
}

static void runTick() {
  switch (rphase) {
    case R_MOVE:
      if (!mo.active) afterStep();
      break;
    case R_PAUSE:
      if ((int32_t)(millis() - pauseUntilMs) >= 0) beginStep();
      break;
    default: break;
  }
}

static void cancelMotion() {
  mo.active = false;
  rphase = R_IDLE;
}

// Chay 1 chuoi buoc da nap trong seq[]. report = kich ban that (RUN/RUNHOLD).
static void startRun(bool report, bool hold) {
  cancelMotion();
  seqIdx = 0;
  runReport = report;
  runHold = hold;
  if (report) {
    stopBelt(false);
    noDetectPending = false;
    sysState = ST_RUNNING;
    sendMsg("RUN_START:" + String(seqCount));
    sendMsg("STATE:RUNNING");
  }
  beginStep();
}

// Chay don gian 1 muc tieu (SERVO / HOME): khong bao DONE, khong dieu khien belt
static void startSimple(const uint16_t tgt[SERVO_COUNT]) {
  for (uint8_t i = 0; i < SERVO_COUNT; i++) seq[0][i] = tgt[i];
  seqCount = 1;
  startRun(false, false);
}

static void handleRun(const String& payload, bool hold) {
  if (scriptBusy()) { errorMsg("BUSY: dang chay kich ban"); return; }
  if (payload.isEmpty() || payload.endsWith("|")) { errorMsg("RUN: buoc rong"); return; }
  seqCount = 0;
  int pos = 0, len = payload.length();
  while (pos < len) {
    if (seqCount >= MAX_STEPS) { errorMsg("RUN: qua 30 buoc"); return; }
    int bar = payload.indexOf('|', pos);
    String st = (bar < 0) ? payload.substring(pos) : payload.substring(pos, bar);
    pos = (bar < 0) ? len : bar + 1;
    st.trim();
    if (!parseSix(st, 180, seq[seqCount])) { errorMsg("RUN: can dung 6 goc 0..180 moi buoc"); return; }
    seqCount++;
  }
  logMsg("RUN received " + String(seqCount) + " steps");
  startRun(true, hold);
}

// ============================== LENH UART ==============================
static void cmdGetPos() {
  String m = "POS:";
  for (uint8_t i = 0; i < SERVO_COUNT; i++) { m += String((uint16_t)(actualAngles[i] + 0.5f)); if (i < SERVO_COUNT - 1) m += ","; }
  sendMsg(m);
}

static void cmdStop() {
  stopBelt(true);
  cancelMotion();
  seqCount = seqIdx = 0;
  runReport = runHold = false;
  sysState = ST_IDLE;
  noDetectPending = false;
  detectionTimeoutReported = false;
  logMsg("STOP - sequence cancelled");
  sendMsg("STATE:IDLE");
}

static void releaseObject() {
  if (sysState == ST_DETECTING || sysState == ST_WAIT_PHASE2) {
    cancelMotion();
    runReport = runHold = false;
    sysState = ST_IDLE;
    noDetectPending = false;
    detectionTimeoutReported = false;
    sensorBlockHandled = true;                    // khong kich hoat lai cho den khi vat roi khoi cam bien
    logMsg("Object released");
    sendMsg("STATE:IDLE");
    if (beltRequested) startBelt();
  } else {
    logMsg("RELEASE_OBJECT ignored: no sensor-held object");
  }
}

static void handleCommand(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;

  if (cmd == "PING") { sendMsg("PONG"); return; }
  if (cmd == "GETPOS") { cmdGetPos(); return; }
  if (cmd == "STOP") { cmdStop(); return; }
  if (cmd == "PAUSE_ARM") {
    // Chi cho vat di qua neu bang tai da duoc bat, khong tu khoi dong khi dang day tay.
    if (sysState == ST_DETECTING) releaseObject();
    else if (sysState == ST_IDLE) cancelMotion();
    else cmdStop();
    return;
  }

  if ((!pcaReady || !mapReady) && (cmd.startsWith("SERVO:") || cmd == "HOME" ||
      cmd.startsWith("RUN:") || cmd.startsWith("RUNHOLD:"))) {
    errorMsg("PCA9685: kiem tra I2C va SETMAP truoc khi chay");
    return;
  }

  if (cmd.startsWith("SERVO:")) {                                  // SERVO:<1..6>:<goc>
    int p2 = cmd.indexOf(':', 6);
    if (p2 < 0) { errorMsg("Bad SERVO format"); return; }
    uint16_t id, ang;
    if (!parseNumber(cmd.substring(6, p2), SERVO_COUNT, id) || !id ||
        !parseNumber(cmd.substring(p2 + 1), 180, ang)) { errorMsg("SERVO: id 1..6, goc 0..180"); return; }
    if (scriptBusy()) { errorMsg("BUSY: dang chay kich ban"); return; }
    uint16_t tgt[SERVO_COUNT];
    for (uint8_t i = 0; i < SERVO_COUNT; i++) tgt[i] = (uint16_t)(actualAngles[i] + 0.5f);
    tgt[id - 1] = ang;
    startSimple(tgt);
    logMsg("Motor " + String(id) + " (" + SERVO_NAMES[id - 1] + ") -> " + String(ang));
    return;
  }

  if (cmd == "HOME") {
    if (scriptBusy()) { errorMsg("BUSY: dang chay kich ban"); return; }
    uint16_t tgt[SERVO_COUNT];
    for (uint8_t i = 0; i < SERVO_COUNT; i++) tgt[i] = homeAngles[i];
    startSimple(tgt);
    logMsg("Moving to HOME");
    return;
  }

  if (cmd.startsWith("SETHOME:")) {                                // SETHOME:a,b,c,d,e,f|ms
    String pl = cmd.substring(8);
    int bar = pl.indexOf('|');
    String an = (bar < 0) ? pl : pl.substring(0, bar);
    uint16_t delayMs = 0, v[SERVO_COUNT];
    if (!parseSix(an, 180, v) || (bar >= 0 && !parseNumber(pl.substring(bar + 1), 10000, delayMs))) {
      errorMsg("SETHOME: sai goc hoac delay"); return;
    }
    for (uint8_t i = 0; i < SERVO_COUNT; i++) {
      homeAngles[i] = v[i];
      if (!servosActive) actualAngles[i] = v[i];
    }
    homeDelayMs = delayMs;
    String ack = "HOME_SET:";
    for (uint8_t i = 0; i < SERVO_COUNT; i++) { ack += String(homeAngles[i]); if (i < SERVO_COUNT - 1) ack += ","; }
    sendMsg(ack + "|" + String(homeDelayMs));
    return;
  }
  if (cmd == "GETHOME") {
    String m = "HOME:";
    for (uint8_t i = 0; i < SERVO_COUNT; i++) { m += String(homeAngles[i]); if (i < SERVO_COUNT - 1) m += ","; }
    sendMsg(m + "|" + String(homeDelayMs));
    return;
  }

  if (cmd.startsWith("RUNHOLD:")) { handleRun(cmd.substring(8), true); return; }
  if (cmd.startsWith("RUN:")) { handleRun(cmd.substring(4), false); return; }

  if (cmd == "NO_DETECT") {
    if (sysState == ST_DETECTING) {
      uint32_t held = millis() - sensorTriggerMs;
      if (held < HOLD_MIN_MS) { noDetectPending = true; logMsg("NO_DETECT queued (held=" + String(held) + "ms)"); return; }
      releaseObject();
    }
    return;
  }
  if (cmd == "RELEASE_OBJECT") { releaseObject(); return; }

  // ----- Bang kenh PCA -----
  if (cmd.startsWith("SETMAP:")) {
    if (!pcaReady) { errorMsg("PCA9685: kiem tra I2C va reset board"); return; }
    uint16_t v[SERVO_COUNT], used = 0;
    if (!parseSix(cmd.substring(7), 15, v)) { errorMsg("SETMAP: can 6 kenh 0..15"); return; }
    bool changed = false;
    for (uint8_t i = 0; i < SERVO_COUNT; i++) {
      if (used & (1U << v[i])) { errorMsg("SETMAP: trung kenh"); return; }
      used |= 1U << v[i];
      if (v[i] != pcaChannel[i]) changed = true;
    }
    if (changed && rphase != R_IDLE) { errorMsg("SETMAP: dung canh tay truoc"); return; }
    if (changed && servosActive) {
      for (uint8_t ch : pcaChannel) if (!(used & (1U << ch)) && !writePwm(ch, 4096)) return;
    }
    for (uint8_t i = 0; i < SERVO_COUNT; i++) pcaChannel[i] = (uint8_t)v[i];
    if (changed && servosActive) writeAllServosAtActual();
    if (!pcaReady) return;
    mapReady = true;
    String ack = "MAP_SET:";
    for (uint8_t i = 0; i < SERVO_COUNT; i++) { ack += String(pcaChannel[i]); if (i < SERVO_COUNT - 1) ack += ","; }
    sendMsg(ack);
    return;
  }
  if (cmd == "GETMAP") {
    String m = "MAP:";
    for (uint8_t i = 0; i < SERVO_COUNT; i++) { m += String(pcaChannel[i]); if (i < SERVO_COUNT - 1) m += ","; }
    sendMsg(m);
    return;
  }
  // ----- Bang tai -----
  if (cmd == "BELT:START" || cmd == "CONVEYOR:ON") { startBelt(); return; }
  if (cmd == "BELT:STOP" || cmd == "CONVEYOR:OFF") { stopBelt(true); return; }
  if (cmd.startsWith("BELT:DIR:")) {
    String d = cmd.substring(9); d.trim(); d.toUpperCase();
    if (d != "FWD" && d != "REV") { errorMsg("BELT:DIR phai la FWD hoac REV"); return; }
    if (beltRequested || millis() - belt.stoppedMs < DIR_DEADTIME_MS) {
      errorMsg("BELT:DIR can dung bang tai 800 ms truoc khi doi chieu"); return;
    }
    belt.direction = d == "FWD" ? BELT_FWD : BELT_REV;
    return;
  }
  if (cmd.startsWith("BELT:SPEED:")) {
    uint16_t pct;
    if (!parseNumber(cmd.substring(11), 100, pct)) { errorMsg("BELT:SPEED phai 0..100"); return; }
    belt.usePID = true;
    belt.targetRPM = pct * 0.6f;                  // 100% = 60 RPM
    if (!pct) stopBelt(true);
    else if (belt.state != BELT_STOP) belt.targetDuty = (uint8_t)(BTS_DUTY_MAX * belt.targetRPM / 100.0f);
    logMsg("Belt speed " + String(pct) + "% (target RPM=" + String(belt.targetRPM, 1) + ")");
    return;
  }
  if (cmd.startsWith("BELT:DUTY:")) {
    uint16_t d;
    if (!parseNumber(cmd.substring(10), 255, d)) { errorMsg("BELT:DUTY phai 0..255"); return; }
    belt.usePID = false;
    belt.manualDuty = d;
    if (!d) stopBelt(true);
    else if (belt.state != BELT_STOP) belt.targetDuty = d;
    logMsg("Belt duty " + String(d) + " (open-loop)");
    return;
  }
  if (cmd == "BELT:STATUS") { sendMsg(beltStatus()); return; }
  if (cmd.startsWith("BELT:PID:")) {
    String s = cmd.substring(9);
    int p1 = s.indexOf(','), p2 = s.indexOf(',', p1 + 1);
    if (p1 < 0 || p2 < 0) { errorMsg("BELT:PID can Kp,Ki,Kd"); return; }
    belt.kp = s.substring(0, p1).toFloat(); belt.ki = s.substring(p1 + 1, p2).toFloat(); belt.kd = s.substring(p2 + 1).toFloat();
    belt.integral = belt.lastErr = 0;
    return;
  }

  // ----- Toc do / che do chay -----
  if (cmd.startsWith("SETSPEED:")) {
    int p = cmd.indexOf(':', 9);
    if (p < 0) { errorMsg("SETSPEED:<steps>:<delay>"); return; }
    smoothSteps = constrain(cmd.substring(9, p).toInt(), 8, 90);
    smoothDelay = constrain(cmd.substring(p + 1).toInt(), 15, 30);
    logMsg("Speed steps=" + String(smoothSteps) + " delay=" + String(smoothDelay));
    return;
  }
  if (cmd.startsWith("SETPAUSE:")) { stepPauseDelay = constrain(cmd.substring(9).toInt(), 0, 5000); logMsg("Pause=" + String(stepPauseDelay)); return; }
  if (cmd.startsWith("SETCONTINUOUS:")) {
    String s = cmd.substring(14); s.trim(); s.toLowerCase();
    continuousMode = (s == "on" || s == "1" || s == "true");
    logMsg(String("Continuous=") + (continuousMode ? "on" : "off"));
    return;
  }

  if (cmd == "STATUS") {
    const char* ss[] = {"IDLE", "DETECTING", "RUNNING", "WAIT_PHASE2"};
    sendMsg(String("STATUS:state=") + ss[sysState] + ",belt=" + (belt.state == BELT_STOP ? "STOP" : "RUN") +
            ",blocked=" + (sysState != ST_IDLE ? "1" : "0") + ",sensor=" + (digitalRead(SENSOR_PIN) == SENSOR_ACTIVE ? "BLOCK" : "CLEAR") +
            ",pca=" + (pcaReady ? "OK" : "ERROR") + ",map=" + (mapReady ? "OK" : "WAIT") +
            ",drive=" + (beltReady ? "OK" : "ERROR") +
            ",sda=" + SDA_PIN + ",scl=" + SCL_PIN + ",addr=0x" + String(PCA_ADDR, HEX) +
            ",i2c=" + (pcaReady ? String("OK") : pcaFault) + ",uptime_ms=" + millis());
    return;
  }

  errorMsg("Unknown command: " + cmd);
}

// ============================== CAM BIEN + QUY TRINH DETECT ==============================
static void checkSensor() {
  if (scriptBusy() || sysState != ST_IDLE) return;            // dang ban
  int val = digitalRead(SENSOR_PIN);
  uint32_t now = millis();
  if (val == SENSOR_ACTIVE) {
    if (!sensorLowActive) { sensorLowActive = true; sensorLowSinceMs = now; }
  } else {
    sensorLowActive = false;
    sensorBlockHandled = false;
  }
  if (val == SENSOR_ACTIVE && belt.state != BELT_STOP && !sensorBlockHandled && sensorLowActive &&
      (now - sensorLowSinceMs) >= SENSOR_DEBOUNCE_MS) {
    sensorBlockHandled = true;
    stopBelt(false);
    logMsg("Obstacle detected (debounced)");
    sendMsg("SENSOR:BLOCK");
    sendMsg("STATE:SENSOR_BLOCK");
    noDetectPending = false;
    detectionTimeoutReported = false;
    sensorTriggerMs = now;
    sysState = ST_DETECTING;
    sendMsg("DETECT");
    sendMsg("STATE:DETECTING");
  } else if (val != SENSOR_ACTIVE && lastSensorState == SENSOR_ACTIVE) {
    sendMsg("SENSOR:CLEAR");
  }
  lastSensorState = val;
}

static void detectWatchdog() {
  if (sysState != ST_DETECTING) return;
  uint32_t held = millis() - sensorTriggerMs;
  if (held >= DETECT_TIMEOUT_MS && !detectionTimeoutReported) {
    // Khong tu y nha vat: nhan dien/hieu chuan loi thi vat van phai nam yen
    errorMsg("Detection timeout - belt remains stopped");
    sendMsg("STATE:ERROR_WAITING");
    detectionTimeoutReported = true;
  } else if (noDetectPending && held >= HOLD_MIN_MS) {
    releaseObject();
  }
}

// Mat PC (treo / rut cap / tat server): dung bang tai de vat khong tiep tuc vao. Kich ban dang chay van chay not
// (khong bo roi vat giua chung); vat dang giu tai cam bien thi nha bang nut 'Bo qua' khi PC ket noi lai.
static void linkWatchdog() {
  if (!linkSeen || linkLost || millis() - lastRxMs < LINK_TIMEOUT_MS) return;
  linkLost = true;
  stopBelt(true);
  noDetectPending = false;
  errorMsg("Mat ket noi PC - da dung bang tai");
  sendMsg("STATE:LINK_LOST");
}

// ============================== SETUP / LOOP ==============================
// Luu ket qua de STATUS van bao duoc loi khi PC ket noi sau luc khoi dong.
static String i2cScan() {
  String found = "";
  for (uint8_t a = 0x08; a < 0x78; a++) {
    Wire.beginTransmission(a);
    uint8_t result = Wire.endTransmission();
    if (result == 5) return "TIMEOUT";
    if (result == 0) {
      if (found.length()) found += "+";
      found += "0x" + String(a, HEX);
    }
  }
  return found.length() ? found : String("NONE");
}

void setup() {
  pinMode(BTS_RPWM_PIN, OUTPUT);
  pinMode(BTS_LPWM_PIN, OUTPUT);
  digitalWrite(BTS_RPWM_PIN, LOW);
  digitalWrite(BTS_LPWM_PIN, LOW);
  pinMode(SENSOR_PIN, INPUT_PULLUP);
  Serial.setRxBufferSize(1024);
  Serial.begin(115200);
  delay(300);
  Serial.println("\n=== ESP32-S3 Robot phan loai trai cay ===");

  beltReady = beltSetup();
  if (beltReady) {
    logMsg("BTS7960 PWM OK (RPWM=" + String(BTS_RPWM_PIN) + ", LPWM=" + String(BTS_LPWM_PIN) + ")");
    logMsg("Encoder PCNT OK (A=" + String(ENC_A_PIN) + ", B=" + String(ENC_B_PIN) + ", PPR=" + String(ENC_PPR) + ")");
  } else {
    errorMsg("Khoi tao PWM/PCNT that bai, khoa bang tai");
  }

  bool wireReady = Wire.begin(SDA_PIN, SCL_PIN, 400000);
  pcaReady = wireReady && pwm.begin();
  if (pcaReady) {
    // PCA9685 rieng cho tay may co the van giu xung cu sau khi ESP32 reset.
    for (uint8_t ch = 0; ch < 16 && pcaReady; ch++) writePwm(ch, 4096);
  }
  if (pcaReady) {
    pwm.setOscillatorFrequency(27000000);
    pwm.setPWMFreq(SERVO_FREQ);
    delay(50);
    logMsg("PCA9685 OK @0x" + String(PCA_ADDR, HEX) + " (SDA=" + String(SDA_PIN) + ", SCL=" + String(SCL_PIN) + ")");
  } else {
    if (!pcaFault.length()) pcaFault = wireReady ? i2cScan() : String("BUS");
    errorMsg("PCA9685 @0x" + String(PCA_ADDR, HEX) + " (SDA=" + String(SDA_PIN) + ", SCL=" + String(SCL_PIN) + ") I2C=" + pcaFault);
  }

  uint32_t now = millis();
  belt.lastRpmMs = belt.lastPidMs = belt.lastRampMs = now;
  logMsg("Belt STOP, cho SETMAP va lenh dieu khien");
  sendMsg("READY");
  sendMsg("STATE:IDLE");
}

static char rxBuf[768];
static uint16_t rxLen = 0;
static bool discardLine = false;

void loop() {
  // 1) Doc UART khong chan; xu ly toi da moi dong ngay khi du
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n') {
      if (discardLine) { discardLine = false; continue; }
      rxBuf[rxLen] = 0;
      String cmd(rxBuf);
      rxLen = 0;
      if (cmd.isEmpty()) continue;
      lastRxMs = millis();
      linkSeen = true;
      if (linkLost) {
        linkLost = false;
        sendMsg("LINK:OK");
        logMsg("PC ket noi lai - bang tai van dung, bam Start de chay lai");
      }
      handleCommand(cmd);
    } else if (c != '\r' && !discardLine) {
      if (c != 0 && rxLen < sizeof(rxBuf) - 1) rxBuf[rxLen++] = c;
      else { rxLen = 0; discardLine = true; errorMsg("Invalid UART line, dropping until newline"); }
    }
  }

  // 2) Chuyen dong, kich ban, kep
  motionTick();
  runTick();

  // 3) Bang tai + cam bien
  linkWatchdog();
  beltUpdate();
  if (beltResumeAtMs && (int32_t)(millis() - beltResumeAtMs) >= 0) {
    beltResumeAtMs = 0;
    if (beltRequested) startBelt();
  }
  detectWatchdog();
  checkSensor();

  delay(1);
}
