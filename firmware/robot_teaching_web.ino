/*
 * robot_teaching_web.ino  -  ESP32-S3 | Robot phan loai trai cay (quyt / tao / chanh / khong phai qua): canh tay 6 bac + bang tai BTS7960 + cam bien LM393
 *
 * Phan cung:
 *   PCA9685 (0x40)  SDA=GPIO10 SCL=GPIO11 -> CA 6 servo (Base, Shoulder, Elbow, Wrist, Tool Rotate, Gripper)
 *       Moi servo cam vao KENH CH0..CH15 BAT KY; doi kenh ngay tren web (lenh SETMAP), khong can sua/nap lai Arduino.
 *   BTS7960         RPWM=GPIO2  LPWM=GPIO4   (R_EN/L_EN noi 5V)
 *   Encoder bang tai A=GPIO5  B=GPIO6  (JGB37-545, 330 xung/vong truc ra)
 *   Cam bien LM393  GPIO19 (LOW = co vat)
 *   UART qua USB (CH343) 115200
 *
 * Dac diem:
 *   - Khong dung delay() chan: canh tay chay bang bo dem thoi gian, lenh STOP dung duoc NGAY giua chung.
 *   - Bang kenh PCA chinh duoc luc chay (SETMAP), nhung se ve mac dinh khi board khoi dong lai;
 *     server traicay.py luu bang kenh va tu gui lai moi khi ket noi / khi board bao READY.
 *
 * Giao thuc (moi lenh 1 dong, ket thuc bang ky tu xuong dong):
 *   ESP32 -> PC : READY, STATE:<..>, SENSOR:BLOCK|CLEAR, DETECT, DONE, RUN_START:n, RUN_END, STEP:i/n,
 *                 POS:a,b,c,d,e,f, MAP:.., PONG, LOG:<..>, ERROR:<..>, ...
 *   PC -> ESP32 : PING (moi 2s; mat > 6s thi ESP32 dung bang tai, bao LINK_LOST) | SERVO:<1..6>:<goc> | HOME | SETHOME:a,b,c,d,e,f|ms | GETHOME | GETPOS
 *                 RUN:<b1>|<b2>|.. | RUNHOLD:<..> | STOP | NO_DETECT | RELEASE_OBJECT
 *                 SETMAP:c0,c1,c2,c3,c4,c5 | GETMAP     (servo 1..6 -> kenh PCA 0..15, khong trung nhau)
 *                 BELT:START|STOP|DIR:FWD|REV|SPEED:<0..100>|DUTY:<0..255>|STATUS|PID:kp,ki,kd
 *                 CONVEYOR:ON|OFF | SETSPEED:<steps>:<ms> | SETPAUSE:<ms> | SETCONTINUOUS:on|off | STATUS
 *   Moi buoc kich ban: "b,s,e,w,t,g" (6 goc 0..180).
 */

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include "driver/pcnt.h"          // API PCNT cu (van dung duoc voi core 3.x)

// ============================== CHAN / PHAN CUNG ==============================
#define SDA_PIN          10
#define SCL_PIN          11
#define PCA_ADDR         0x40

#define BTS_RPWM_PIN     2
#define BTS_LPWM_PIN     4
#define BTS_FREQ_HZ      5000
#define BTS_BITS         8
#define BTS_DUTY_MAX     240      // tran duty khi toc do = 100%

#define ENC_A_PIN        5
#define ENC_B_PIN        6
#define ENC_PPR          330

#define SENSOR_PIN       19
#define SENSOR_ACTIVE    LOW      // LM393 active-LOW

#define SERVO_FREQ       50
#define SERVO_COUNT      6
#define MAX_STEPS        30

// ============================== CAU HINH SERVO ==============================
Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver();
const char* SERVO_NAMES[SERVO_COUNT] = {"Base", "Shoulder", "Elbow", "Wrist", "Tool Rotate", "Gripper"};

// Loai servo theo tung khop:
//   [0] Base        : 35kg Digital Servo (500..2500 us)
//   [1] Shoulder    : MG996R (tim)       (550..2400 us)
//   [2] Elbow       : MG996R (tim)       (550..2400 us)
//   [3] Wrist       : MG996R (tim)       (550..2400 us)
//   [4] Tool Rotate : MG995R (vang)      (550..2400 us)
//   [5] Gripper     : MG996R (tim)       (550..2400 us)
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
const uint16_t MAX_MOVE_MS = 1800;
uint8_t  smoothSteps = 18;                      // so mau toi thieu cho moi chuyen dong
uint8_t  smoothDelay = 20;                      // chu ky cap nhat quy dao (ms)
uint16_t stepPauseDelay = 120;                  // nghi giua 2 buoc kich ban (ms)
bool     continuousMode = false;                // true: khong nghi giua cac buoc

// ============================== TRANG THAI HE THONG ==============================
enum SystemState { ST_IDLE, ST_DETECTING, ST_RUNNING, ST_WAIT_PHASE2 };
SystemState sysState = ST_IDLE;

bool conveyorRunning = false;
bool conveyorBlockedBySensor = false;     // belt phai dung tu luc sensor thay vat den khi het kich ban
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
bool linkSeen = false;                    // da nhan it nhat 1 byte tu PC (chua co PC thi chua canh bao)
bool linkLost = false;
const uint32_t DETECT_TIMEOUT_MS = 45000;   // > thoi gian nhan dien toi da cua server (3 lan thu x 3 lan VERIFY ~ 35 giay)

// ---- Chuyen dong (non-blocking) ----
struct Motion {
  bool active;
  float start[SERVO_COUNT], diff[SERVO_COUNT];
  uint16_t steps, idx;
  uint16_t target[SERVO_COUNT];
  uint32_t nextMs;
} mo = {false};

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
  BeltState state = BELT_STOP;
  uint8_t targetDuty = 0, currentDuty = 0;
  float targetRPM = 60.0f, currentRPM = 0.0f;
  float kp = 1.5f, ki = 0.2f, kd = 0.0f, integral = 0, lastErr = 0;
  bool usePID = true;
  uint32_t lastRampMs = 0, lastPidMs = 0, lastRpmMs = 0, lastDirMs = 0, stallStartMs = 0;
  int32_t accum = 0;
  int16_t lastRaw = 0;
  bool stalled = false;
} belt;
const uint8_t  RAMP_STEP = 5;
const uint16_t RAMP_MS = 20, PID_MS = 100, RPM_MS = 200, STALL_MS = 1500;
const uint32_t DIR_DEADTIME_MS = 800;

// ============================== TIEN ICH ==============================
static void sendMsg(const String& m) { Serial.println(m); }
static void logMsg(const String& m)  { Serial.println("LOG:" + m); }
static void errorMsg(const String& m){ Serial.println("ERROR:" + m); }

// Tach chuoi so nguyen ngan cach boi dau phay -> out[]; tra ve so phan tu doc duoc
static int parseInts(const String& s, long* out, int maxN) {
  int n = 0, pos = 0, len = s.length();
  while (n < maxN && pos <= len) {
    int c = s.indexOf(',', pos);
    String t = (c < 0) ? s.substring(pos) : s.substring(pos, c);
    t.trim();
    if (t.length() == 0 && c < 0) break;
    out[n++] = t.toInt();
    if (c < 0) break;
    pos = c + 1;
  }
  return n;
}

static inline float sCurve(float t) { return t * t * t * (t * (6.0f * t - 15.0f) + 10.0f); }
static inline bool scriptBusy() { return rphase != R_IDLE && runReport; }

// ============================== SERVO ==============================
static uint16_t usToTicks(uint32_t us) { return (uint16_t)roundf(us * 4096.0f / (1000000.0f / SERVO_FREQ)); }

static uint32_t angleToUs(int angle, uint8_t id) {
  angle = constrain(angle, servoMinDeg[id], servoMaxDeg[id]);
  return map(angle, 0, 180, servoMinUs[id], servoMaxUs[id]);
}

// Ghi xung cho 1 servo qua PCA9685 (goc -> xung -> kenh da gan)
static void writeServo(uint8_t id, float angle) {
  if (id >= SERVO_COUNT) return;
  pwm.setPWM(pcaChannel[id], 0, usToTicks(angleToUs((int)(angle + 0.5f), id)));
}

static void writeAllServosAtActual() {
  for (uint8_t i = 0; i < SERVO_COUNT; i++) writeServo(i, actualAngles[i]);
}

// ============================== CHUYEN DONG MUOT ==============================
static uint16_t computeSteps(const float diff[SERVO_COUNT]) {
  float needMs = MIN_MOVE_MS;
  for (uint8_t i = 0; i < SERVO_COUNT; i++) {
    float ms = fabsf(diff[i]) * 1000.0f / JOINT_MAX_DPS[i];
    if (ms > needMs) needMs = ms;
  }
  needMs = constrain(needMs, (float)MIN_MOVE_MS, (float)MAX_MOVE_MS);
  uint16_t bySpeed = (uint16_t)ceilf(needMs / smoothDelay);
  return constrain(max<uint16_t>(bySpeed, smoothSteps), 8, 120);
}

// Dat muc tieu moi; tat ca khop toi cung luc (cung quy dao S-curve).
static void motionStart(const uint16_t tgt[SERVO_COUNT]) {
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
  mo.nextMs = millis();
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
  mo.nextMs += smoothDelay;
}

// ============================== BELT ==============================
static inline void beltWrite(uint8_t r, uint8_t l) { ledcWrite(BTS_RPWM_PIN, r); ledcWrite(BTS_LPWM_PIN, l); }

static void beltSetup() {
  ledcAttach(BTS_RPWM_PIN, BTS_FREQ_HZ, BTS_BITS);
  ledcAttach(BTS_LPWM_PIN, BTS_FREQ_HZ, BTS_BITS);
  beltWrite(0, 0);

  pcnt_config_t a = {};
  a.pulse_gpio_num = ENC_A_PIN; a.ctrl_gpio_num = ENC_B_PIN;
  a.lctrl_mode = PCNT_MODE_REVERSE; a.hctrl_mode = PCNT_MODE_KEEP;
  a.pos_mode = PCNT_COUNT_INC; a.neg_mode = PCNT_COUNT_DEC;
  a.counter_h_lim = 32767; a.counter_l_lim = -32768;
  a.unit = PCNT_UNIT_0; a.channel = PCNT_CHANNEL_0;
  pcnt_unit_config(&a);
  pcnt_config_t b = a;
  b.pulse_gpio_num = ENC_B_PIN; b.ctrl_gpio_num = ENC_A_PIN; b.channel = PCNT_CHANNEL_1;
  pcnt_unit_config(&b);
  pcnt_counter_pause(PCNT_UNIT_0);
  pcnt_counter_clear(PCNT_UNIT_0);
  pcnt_counter_resume(PCNT_UNIT_0);
}

static void beltReadRpm() {
  uint32_t now = millis();
  if (now - belt.lastRpmMs < RPM_MS) return;
  int16_t raw = 0;
  pcnt_get_counter_value(PCNT_UNIT_0, &raw);
  int32_t d = (int32_t)raw - (int32_t)belt.lastRaw;
  if (d > 32767) d -= 65536;
  if (d < -32767) d += 65536;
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
  if (belt.state == BELT_STOP || belt.currentDuty < 50) { belt.stalled = false; belt.stallStartMs = 0; return; }
  if (belt.stallStartMs == 0) { belt.stallStartMs = now; return; }
  if (now - belt.stallStartMs >= STALL_MS) {
    bool st = fabsf(belt.currentRPM) < 5.0f;
    if (st && !belt.stalled) logMsg("Belt STALL: duty=" + String(belt.currentDuty) + " nhung RPM=" + String(belt.currentRPM, 1));
    belt.stalled = st;
    belt.stallStartMs = now;
  }
}

static void beltUpdate() { beltReadRpm(); beltPid(); beltRampApply(); beltStallCheck(); }

static void beltSetState(BeltState s) {
  if (s == belt.state) return;
  uint32_t now = millis();
  if ((belt.state == BELT_FWD && s == BELT_REV) || (belt.state == BELT_REV && s == BELT_FWD)) {
    if (now - belt.lastDirMs < DIR_DEADTIME_MS) { logMsg("Doi chieu belt bi chan (deadtime)"); return; }
  }
  if (s == BELT_STOP) belt.targetDuty = 0;
  else if (belt.usePID) belt.targetDuty = (uint8_t)(BTS_DUTY_MAX * belt.targetRPM / 100.0f);
  belt.state = s;
  belt.lastDirMs = now;
  belt.integral = 0;
}

static void setConveyor(bool on) {
  if (on && conveyorBlockedBySensor) { logMsg("Belt start bi chan: dang xu ly vat/kich ban"); return; }
  conveyorRunning = on;
  if (on) { if (belt.state == BELT_STOP) beltSetState(BELT_FWD); }
  else beltSetState(BELT_STOP);
}

static String beltStatus() {
  const char* st = belt.state == BELT_FWD ? "FWD" : belt.state == BELT_REV ? "REV" : "STOPPED";
  return String("BELT_STATUS:rpm=") + String(belt.currentRPM, 1) + ",duty=" + belt.currentDuty +
         ",target_duty=" + belt.targetDuty + ",state=" + st + ",target_rpm=" + String(belt.targetRPM, 1) +
         ",pid=" + String(belt.kp, 2) + "," + String(belt.ki, 2) + "," + String(belt.kd, 2) +
         ",stalled=" + (belt.stalled ? "1" : "0");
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
    conveyorBlockedBySensor = true;
    setConveyor(false);
    sendMsg("STATE:WAIT_PHASE2");
  } else {
    sysState = ST_IDLE;
    sendMsg("STATE:IDLE");
    conveyorBlockedBySensor = false;
    beltResumeAtMs = millis() + 200;              // bat lai belt sau 200ms (khong chan)
  }
  runReport = false;
}

static void beginStep() {
  if (seqIdx >= seqCount) { finishRun(); return; }
  if (runReport) {
    sendMsg("STEP:" + String(seqIdx + 1) + "/" + String(seqCount));
    logMsg("Step " + String(seqIdx + 1) + "/" + String(seqCount));
  }
  motionStart(seq[seqIdx]);
  rphase = R_MOVE;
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
    sysState = ST_RUNNING;
    sendMsg("RUN_START:" + String(seqCount));
    sendMsg("STATE:RUNNING");
  }
  beginStep();
}

// Chay don gian 1 muc tieu (SERVO / HOME): khong bao DONG, khong dieu khien belt
static void startSimple(const uint16_t tgt[SERVO_COUNT]) {
  for (uint8_t i = 0; i < SERVO_COUNT; i++) seq[0][i] = tgt[i];
  seqCount = 1;
  startRun(false, false);
}

static void handleRun(const String& payload, bool hold) {
  if (scriptBusy()) { errorMsg("BUSY: dang chay kich ban"); return; }
  seqCount = 0;
  int pos = 0, len = payload.length();
  while (pos < len && seqCount < MAX_STEPS) {
    int bar = payload.indexOf('|', pos);
    String st = (bar < 0) ? payload.substring(pos) : payload.substring(pos, bar);
    pos = (bar < 0) ? len : bar + 1;
    st.trim();
    if (st.length() == 0) break;
    long v[SERVO_COUNT] = {90, 90, 90, 90, 90, 90};
    parseInts(st, v, SERVO_COUNT);
    for (uint8_t i = 0; i < SERVO_COUNT; i++) seq[seqCount][i] = (uint16_t)constrain(v[i], 0, 180);
    seqCount++;
  }
  logMsg("RUN received " + String(seqCount) + " steps");
  if (seqCount == 0) { errorMsg("Empty RUN sequence"); return; }
  startRun(true, hold);
}

// ============================== LENH UART ==============================
static void cmdGetPos() {
  String m = "POS:";
  for (uint8_t i = 0; i < SERVO_COUNT; i++) { m += String((uint16_t)(actualAngles[i] + 0.5f)); if (i < SERVO_COUNT - 1) m += ","; }
  sendMsg(m);
}

static void cmdStop() {
  cancelMotion();
  seqCount = seqIdx = 0;
  runReport = runHold = false;
  sysState = ST_IDLE;
  conveyorBlockedBySensor = false;
  noDetectPending = false;
  detectionTimeoutReported = false;
  beltResumeAtMs = 0;
  logMsg("STOP - sequence cancelled");
  sendMsg("STATE:IDLE");
}

static void releaseObject() {
  if (sysState == ST_DETECTING || sysState == ST_WAIT_PHASE2) {
    cancelMotion();
    runReport = runHold = false;
    sysState = ST_IDLE;
    conveyorBlockedBySensor = false;
    noDetectPending = false;
    detectionTimeoutReported = false;
    sensorBlockHandled = true;                    // khong kich hoat lai cho den khi vat roi khoi cam bien
    logMsg("Object released by operator - resuming conveyor");
    sendMsg("STATE:IDLE");
    setConveyor(true);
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

  if (cmd.startsWith("SERVO:")) {                                  // SERVO:<1..6>:<goc>
    int p2 = cmd.indexOf(':', 6);
    if (p2 < 0) { errorMsg("Bad SERVO format"); return; }
    int id = cmd.substring(6, p2).toInt();
    long ang = cmd.substring(p2 + 1).toInt();
    if (id < 1 || id > SERVO_COUNT) { errorMsg("Invalid motor id (use 1..6)"); return; }
    if (scriptBusy()) { errorMsg("BUSY: dang chay kich ban"); return; }
    uint16_t tgt[SERVO_COUNT];
    for (uint8_t i = 0; i < SERVO_COUNT; i++) tgt[i] = (uint16_t)(actualAngles[i] + 0.5f);
    tgt[id - 1] = (uint16_t)constrain(ang, 0, 180);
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
    long delayMs = (bar < 0) ? 0 : pl.substring(bar + 1).toInt();
    long v[SERVO_COUNT] = {90, 90, 90, 90, 90, 90};
    parseInts(an, v, SERVO_COUNT);
    for (uint8_t i = 0; i < SERVO_COUNT; i++) homeAngles[i] = (uint16_t)constrain(v[i], 0, 180);
    homeDelayMs = (uint16_t)constrain(delayMs, 0, 10000);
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
      logMsg("No detection - resuming conveyor");
      sysState = ST_IDLE;
      conveyorBlockedBySensor = false;
      noDetectPending = false;
      detectionTimeoutReported = false;
      setConveyor(true);
    }
    return;
  }
  if (cmd == "RELEASE_OBJECT") { releaseObject(); return; }

  // ----- Bang kenh PCA -----
  if (cmd.startsWith("SETMAP:")) {
    long v[SERVO_COUNT];
    if (parseInts(cmd.substring(7), v, SERVO_COUNT) != SERVO_COUNT) { errorMsg("SETMAP: can 6 kenh"); return; }
    for (uint8_t i = 0; i < SERVO_COUNT; i++) if (v[i] < 0 || v[i] > 15) { errorMsg("SETMAP: kenh ngoai [0..15]"); return; }
    for (uint8_t i = 0; i < SERVO_COUNT; i++) pcaChannel[i] = (uint8_t)v[i];
    String ack = "MAP_SET:";
    for (uint8_t i = 0; i < SERVO_COUNT; i++) { ack += String(pcaChannel[i]); if (i < SERVO_COUNT - 1) ack += ","; }
    sendMsg(ack);
    writeAllServosAtActual();
    return;
  }
  if (cmd == "GETMAP") {
    String m = "MAP:";
    for (uint8_t i = 0; i < SERVO_COUNT; i++) { m += String(pcaChannel[i]); if (i < SERVO_COUNT - 1) m += ","; }
    sendMsg(m);
    return;
  }
  // ----- Bang tai -----
  if (cmd == "BELT:START" || cmd == "CONVEYOR:ON") { setConveyor(true); return; }
  if (cmd == "BELT:STOP" || cmd == "CONVEYOR:OFF") { setConveyor(false); return; }
  if (cmd.startsWith("BELT:DIR:")) {
    String d = cmd.substring(9); d.trim(); d.toUpperCase();
    if (d == "FWD") { if (belt.state == BELT_REV) beltSetState(BELT_FWD); else if (belt.state == BELT_STOP) belt.state = BELT_FWD; }
    else if (d == "REV") { if (belt.state == BELT_FWD) beltSetState(BELT_REV); else if (belt.state == BELT_STOP) belt.state = BELT_REV; }
    else errorMsg("BELT:DIR phai la FWD hoac REV");
    return;
  }
  if (cmd.startsWith("BELT:SPEED:")) {
    int pct = cmd.substring(11).toInt();
    if (pct < 0 || pct > 100) { errorMsg("BELT:SPEED phai 0..100"); return; }
    belt.usePID = true;
    belt.targetRPM = pct * 0.6f;                  // 100% = 60 RPM
    if (belt.state != BELT_STOP) belt.targetDuty = (uint8_t)(BTS_DUTY_MAX * pct / 100.0f);
    logMsg("Belt speed " + String(pct) + "% (target RPM=" + String(belt.targetRPM, 1) + ")");
    return;
  }
  if (cmd.startsWith("BELT:DUTY:")) {
    int d = cmd.substring(10).toInt();
    if (d < 0 || d > 255) { errorMsg("BELT:DUTY phai 0..255"); return; }
    belt.usePID = false;
    if (belt.state == BELT_STOP && d > 0) belt.state = BELT_FWD;
    belt.targetDuty = (uint8_t)d;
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
            ",blocked=" + (conveyorBlockedBySensor ? "1" : "0") + ",uptime_ms=" + millis());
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
  if (val == SENSOR_ACTIVE && conveyorRunning && !sensorBlockHandled && sensorLowActive &&
      (now - sensorLowSinceMs) >= SENSOR_DEBOUNCE_MS) {
    sensorBlockHandled = true;
    logMsg("Obstacle detected (debounced)");
    sendMsg("SENSOR:BLOCK");
    sendMsg("STATE:SENSOR_BLOCK");
    setConveyor(false);
    conveyorBlockedBySensor = true;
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
    logMsg("Queued NO_DETECT accepted - resuming conveyor");
    sysState = ST_IDLE;
    conveyorBlockedBySensor = false;
    noDetectPending = false;
    setConveyor(true);
  }
}

// Mat PC (treo / rut cap / tat server): dung bang tai de vat khong tiep tuc vao. Kich ban dang chay van chay not
// (khong bo roi vat giua chung); vat dang giu tai cam bien thi nha bang nut 'Bo qua' khi PC ket noi lai.
static void linkWatchdog() {
  if (!linkSeen || linkLost || millis() - lastRxMs < LINK_TIMEOUT_MS) return;
  linkLost = true;
  setConveyor(false);
  beltResumeAtMs = 0;
  errorMsg("Mat ket noi PC - da dung bang tai");
  sendMsg("STATE:LINK_LOST");
}

// ============================== SETUP / LOOP ==============================
static void i2cScan() {
  String found = "";
  for (uint8_t a = 0x08; a < 0x78; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) found += "0x" + String(a, HEX) + " ";
  }
  logMsg("I2C scan: " + (found.length() ? found : String("khong thay thiet bi nao")));
}

void setup() {
  Serial.setRxBufferSize(1024);
  Serial.begin(115200);
  delay(300);
  Serial.println("\n=== ESP32-S3 Robot phan loai trai cay ===");

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000); 
  Wire.beginTransmission(PCA_ADDR);
  if (Wire.endTransmission() == 0) {
    pwm.begin();
    pwm.setOscillatorFrequency(27000000);
    pwm.setPWMFreq(SERVO_FREQ);
    delay(50);
    logMsg("PCA9685 OK @0x40 (SDA=" + String(SDA_PIN) + ", SCL=" + String(SCL_PIN) + ")");
  } else {
    errorMsg("PCA9685 khong tra loi @0x40 (SDA=" + String(SDA_PIN) + ", SCL=" + String(SCL_PIN) + ") - kiem tra day SDA/SCL, VCC, GND");
    i2cScan();
    pwm.begin();                                   // van khoi tao de lenh sau khong bi loi
    pwm.setPWMFreq(SERVO_FREQ);
  }

  beltSetup();
  logMsg("BTS7960 PWM OK (RPWM=" + String(BTS_RPWM_PIN) + ", LPWM=" + String(BTS_LPWM_PIN) + ")");
  logMsg("Encoder OK (A=" + String(ENC_A_PIN) + ", B=" + String(ENC_B_PIN) + ", PPR=" + String(ENC_PPR) + ")");

  for (uint8_t i = 0; i < SERVO_COUNT; i++) {
    actualAngles[i] = homeAngles[i];
    writeServo(i, actualAngles[i]);
    delay(80);                                     // cap xung lan luot tung servo de giam dong khoi dong gay sut ap
  }
  logMsg("Servo da dat o HOME");

  pinMode(SENSOR_PIN, INPUT);

  uint32_t now = millis();
  belt.lastRpmMs = belt.lastPidMs = belt.lastRampMs = now;
  belt.usePID = true;
  belt.targetRPM = 60.0f;
  belt.state = BELT_FWD;
  belt.targetDuty = (uint8_t)(BTS_DUTY_MAX * belt.targetRPM / 100.0f);
  conveyorRunning = true;
  logMsg("Belt FWD started (target RPM=60), sensor monitoring");

  sendMsg("READY");
  sendMsg("STATE:IDLE");
}

static char rxBuf[768];
static uint16_t rxLen = 0;

void loop() {
  // 1) Doc UART khong chan; xu ly toi da moi dong ngay khi du
  while (Serial.available()) {
    char c = (char)Serial.read();
    lastRxMs = millis();
    linkSeen = true;
    if (linkLost) {
      linkLost = false;
      sendMsg("LINK:OK");
      logMsg("PC ket noi lai - bang tai van dung, bam Start de chay lai");
    }
    if (c == '\n') {
      rxBuf[rxLen] = 0;
      String cmd(rxBuf);
      rxLen = 0;
      handleCommand(cmd);
    } else if (c != '\r') {
      if (rxLen < sizeof(rxBuf) - 1) rxBuf[rxLen++] = c;
      else { rxLen = 0; errorMsg("Cmd too long, dropping buffer"); }
    }
  }

  // 2) Chuyen dong, kich ban, kep
  motionTick();
  runTick();

  // 3) Bang tai + cam bien
  beltUpdate();
  if (beltResumeAtMs && (int32_t)(millis() - beltResumeAtMs) >= 0) {
    beltResumeAtMs = 0;
    if (!conveyorBlockedBySensor && !linkLost) setConveyor(true);
  }
  detectWatchdog();
  linkWatchdog();
  checkSensor();

  delay(1);
}
