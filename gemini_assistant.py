import os
import random
import re
from typing import Any, Dict, List, Optional

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

# Current fast Gemini models
PRIMARY_MODELS = ["gemini-2.5-flash", "gemini-2.0-flash"]

FULL_FORMS = {
    "cop": "**COP (Coefficient of Performance)**: Ratio of refrigeration heat extraction ($Q_{evap}$) to electrical power consumed ($P_{comp}$). $\\text{COP} = Q_{evap} / P_{comp}$.",
    "patchtst": "**PatchTST (Patch Time-Series Transformer)**: Multivariate transformer that segments time-series into temporal patches and applies multi-head self-attention.",
    "t_cab": "**T_cab (Cabinet Temperature)**: Actual physical air temperature inside the refrigerated cabinet (°C).",
    "t_set": "**T_set (Setpoint Temperature)**: Target regulated temperature configured for the unit (°C).",
    "t_evap_sat": "**T_evap_sat (Evaporator Saturation Temperature)**: Boiling saturation temperature of refrigerant in the evaporator coil (°C).",
    "t_cond_sat": "**T_cond_sat (Condenser Saturation Temperature)**: Condensing saturation temperature of refrigerant in the condenser coil (°C).",
    "t_cab_meas": "**T_cab_meas (Measured Cabinet Temperature)**: Temperature reported by the physical thermostat probe (°C).",
    "p_suc": "**P_suc_bar (Suction Pressure)**: Low-side refrigerant pressure entering the compressor (bar).",
    "p_dis": "**P_dis_bar (Discharge Pressure)**: High-side refrigerant pressure exiting the compressor toward the condenser (bar).",
    "p_comp": "**P_comp_W (Compressor Power)**: Active electrical power drawn by the compressor motor (Watts).",
    "n_comp": "**N_comp_Hz (Compressor Speed)**: Inverter operating frequency of the variable-speed compressor (Hz).",
    "q_evap": "**Q_evap_W (Cooling Capacity)**: Rate of thermal heat absorbed from the cabinet by the evaporator (Watts).",
    "rla": "**RLA (Rated Load Amps)**: Maximum continuous current the compressor motor is rated to handle under load.",
    "txv": "**TXV (Thermal Expansion Valve)**: Metering valve regulating liquid refrigerant flow into the evaporator based on superheat.",
}

FAULT_GUIDES = {
    "sensor_drift": """### 🔬 Cabinet Sensor Drift (`SENSOR_DRIFT_PLUS` & `SENSOR_DRIFT_MINUS`)

* **Cause**: The thermostat thermistor drifts out of calibration due to aging or moisture ingress.
* **SENSOR_DRIFT_PLUS**: Probe reads higher than actual ($T_{cab\\_meas} > T_{cab}$). Controller overcools, wasting energy and risking freezing contents.
* **SENSOR_DRIFT_MINUS (High Risk)**: Probe reads lower than actual ($T_{cab\\_meas} < T_{cab}$). Controller cuts compressor power early, letting the cabinet warm up silently.
* **Detection Signature**: Engineered feature `Sensor_Delta = T_cab_meas - T_cab` diverges from 0 alongside abnormal duty-cycle behavior.""",

    "undercharge": """### 🔬 Refrigerant Undercharge (`UNDERCHARGE_MILD` & `UNDERCHARGE_SEVERE`)

* **Cause**: Slow refrigerant leak at flare joints, service ports, or vibration-induced copper pinholes.
* **Thermodynamic Symptoms**:
  1. Suction pressure ($P_{suc}$) drops sharply while superheat climbs.
  2. Evaporator cooling capacity ($Q_{evap}$) collapses even as the compressor runs continuously.
  3. Operating $\\text{COP}$ degrades sharply in severe leaks.
* **Technician Action**: Locate and repair the leak (electronic leak detector / bubble test), replace filter drier, evacuate to <500 microns, and recharge by exact nameplate weight.""",

    "cond_foul": """### 🔬 Condenser Fouling (`COND_FOUL_MILD` & `COND_FOUL_SEVERE`)

* **Cause**: Dust, lint, or grease coats condenser coil fins, blocking heat rejection to ambient air.
* **Thermodynamic Symptoms**:
  1. Condenser saturation temperature ($T_{cond\\_sat}$) and discharge head pressure ($P_{dis}$) climb well above nominal levels.
  2. `CondenserThermalResistanceProxy` increases and compressor power draw rises, lowering $\\text{COP}$.
* **Technician Action**: Isolate power, clean/degrease condenser fins, vacuum debris, verify condenser fan speed, and maintain at least 15 cm rear clearance.""",

    "evap_fan": """### 🔬 Evaporator Fan Faults (`EVAP_FAN_DEG` & `EVAP_FAN_FAIL`)

* **Cause**: Fan blade icing, bearing wear, motor burnout, or relay failure stops cold air circulation over the evaporator coil.
* **Thermodynamic Symptoms**:
  1. Evaporator saturation temperature ($T_{evap\\_sat}$) plunges while cabinet temperature ($T_{cab}$) rises.
  2. Frost accumulates rapidly on the coil and cooling efficiency collapses.
* **Technician Action**: Inspect blades for ice/obstruction, measure motor current draw, run a manual defrost cycle, and test the fan relay/motor assembly.""",

    "overcharge": """### 🔬 Refrigerant Overcharge (`OVERCHARGE`)

* **Cause**: Excess refrigerant charged into the closed loop.
* **Thermodynamic Symptoms**: Liquid backs up in the condenser, raising discharge pressure ($P_{dis}$), increasing subcooling, and risking compressor liquid slugging.
* **Technician Action**: Recover excess refrigerant to manufacturer nameplate mass specification and inspect compressor valves.""",

    "comp_inefficiency": """### 🔬 Compressor Inefficiency (`COMP_INEFFICIENCY`)

* **Cause**: Worn internal reed valves, scroll wraps, or piston rings allow high-side gas to blow back into suction.
* **Thermodynamic Symptoms**: Elevated suction pressure ($P_{suc}$) paired with depressed discharge pressure ($P_{dis}$), collapsing `PressRatio` and $\\text{COP}$.
* **Technician Action**: Perform a compressor pump-down test, verify motor winding resistance and RLA, and replace the compressor assembly if valves fail.""",

    "non_condensables": """### 🔬 Non-Condensables in Circuit (`NON_CONDENSABLES`)

* **Cause**: Air or moisture trapped inside the refrigerant circuit due to incomplete evacuation.
* **Thermodynamic Symptoms**: Excess head pressure ($P_{dis}$) from partial gas pressure and unstable TXV/superheat behavior.
* **Technician Action**: Recover charge, replace filter drier, pull and hold a deep vacuum (<500 microns), and recharge with virgin refrigerant.""",
}

FAULT_RECOMMENDATIONS = {
    "NORMAL": "✅ The refrigeration circuit is operating smoothly within nominal thermodynamic limits. Keep ambient airflow unobstructed.",
    "COND_FOUL": "⚠️ **Action Required**: Condenser coil heat rejection is restricted. Clean dust and debris from condenser fins and verify condenser fan airflow.",
    "UNDERCHARGE": "⚠️ **Action Required**: Low refrigerant charge detected. Leak-test joints and suction lines, repair leaks, evacuate (<500 microns), and recharge by weight.",
    "OVERCHARGE": "⚠️ **Action Required**: Excess refrigerant detected. Recover excess refrigerant to nameplate specification to prevent liquid slugging.",
    "COMP_INEFFICIENCY": "🚨 **Urgent**: Compressor valve blowby / mechanical wear detected. Perform a pump-down test and check motor RLA current draw.",
    "EVAP_FAN": "🚨 **Urgent**: Evaporator airflow degraded or stopped. Clear coil ice/obstructions, verify fan power/relay, and replace failed fan motor if needed.",
    "SENSOR_DRIFT": "🔍 **Sensor Issue**: Thermostat probe is drifting from true cabinet temperature. Recalibrate or replace the NTC/PTC thermistor.",
}


class ThermodynamicAssistantEngine:
    """
    Conversational Copilot for RefriDiagnostics.
    Combines instant local routing for greetings, live telemetry, and thermodynamic/fault
    knowledge with multi-turn Gemini Flash inference when an API key is configured.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        self._client = None
        self._client_key = ""
        self.last_error: Optional[str] = None

    def set_api_key(self, key: str):
        cleaned = (key or "").strip()
        if cleaned != self.api_key:
            self.api_key = cleaned
            self._client = None
            self._client_key = ""
            self.last_error = None

    @staticmethod
    def _is_valid_gemini_key(key: str) -> bool:
        return bool(key and key.startswith("AIzaSy") and len(key) >= 30)

    def _get_client(self):
        if self._client is not None and self._client_key == self.api_key:
            return self._client
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=self.api_key, http_options=types.HttpOptions(timeout=8000))
        self._client_key = self.api_key
        return self._client

    def query(
        self,
        user_message: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        raw_msg = user_message.strip()
        q = raw_msg.lower()

        # 1. Pure greetings (only when message has no follow-up technical question)
        if re.fullmatch(
            r"(hi|hello|hey|good\s+(morning|afternoon|evening)|howdy|sup|yo|hiya|greetings|hola)[!.,\s]*",
            q,
        ):
            return self._handle_greeting(context)

        # 2. Identity & Capabilities Menu
        if any(
            p in q
            for p in (
                "tell me about yourself",
                "who are you",
                "what are you",
                "what is your name",
                "introduce yourself",
                "what do you do",
            )
        ):
            return self._handle_self_introduction()

        if q in {"help", "menu", "commands"} or any(
            p in q
            for p in (
                "what can all the questions i ask",
                "what questions can i ask",
                "what can i ask",
                "what can you do",
                "what are your capabilities",
                "sample questions",
                "example questions",
                "list of questions",
            )
        ):
            return self._handle_questions_menu()

        if any(p in q for p in ("how are you", "how's it going", "how are you doing", "what's up")):
            return self._handle_wellbeing(context)

        if re.fullmatch(r"(thank you|thanks|thx|appreciate it|great job|good job|awesome|perfect|well done)[!.,\s]*", q):
            return random.choice([
                "😊 **You're very welcome!** Let me know if you need any other calculations or troubleshooting advice.",
                "Glad I could help! 🛠️ Keep those condenser coils clear and temperatures steady.",
                "Anytime! I'm here 24/7 monitoring your thermodynamic cycles.",
            ])

        if re.search(r"\b(bye|goodbye|see you|cya|catch you later|take care)\b", q):
            return "👋 **Goodbye!** Keep your condenser coils clean and monitoring active. Reach out whenever you need diagnostic assistance!"

        if "joke" in q or "make me laugh" in q:
            return random.choice([
                "🧊 **Why did the refrigerator join the gym?**\n\n*Because it wanted to stay cool under pressure!*",
                "❄️ **Why are refrigerators terrible at secrets?**\n\n*Because someone is always leaving the door open!*",
                "⚡ **What did the condenser say to the compressor?**\n\n*\"Stop stressing out, you're blowing all our hot air away!\"*",
            ])

        # 3. Live Telemetry / Current Status
        if any(
            p in q
            for p in (
                "current status",
                "current condition",
                "fridge status",
                "how is the fridge",
                "system status",
                "is it normal",
                "latest reading",
                "present status",
                "this run",
            )
        ):
            return self._format_status_report(context)

        # 4. When Gemini API key is configured, let Gemini handle complex/diagnostic "why/how/compare"
        # questions directly with live telemetry; otherwise use instant local domain answers first.
        has_gemini = self._is_valid_gemini_key(self.api_key)
        is_simple_lookup = len(q.split()) <= 9 and not any(w in q for w in ("why ", "compare", "diagnose", "analyze", "recommend"))

        if not has_gemini or is_simple_lookup:
            domain_answer = self._match_domain_knowledge(q, context)
            if domain_answer:
                return domain_answer

        # 5. Gemini Flash Call (for open-ended or live diagnostic reasoning)
        if has_gemini:
            gemini_resp = self._call_gemini_fast(raw_msg, context, chat_history)
            if gemini_resp:
                return gemini_resp
            domain_answer = self._match_domain_knowledge(q, context)
            if domain_answer:
                return domain_answer

        # 6. Helpful fallback
        return self._generate_helpful_fallback(raw_msg, context, self.last_error)

    # -----------------------------------------------------------------
    # Conversational Handlers
    # -----------------------------------------------------------------
    def _handle_greeting(self, context: Optional[Dict[str, Any]]) -> str:
        status = context.get("status", "Nominal") if context else "Nominal"
        cop = context.get("cop_val", 3.0) if context else 3.0
        temp = context.get("temp_val", 4.0) if context else 4.0
        chosen = random.choice([
            "👋 **Hello there!** Welcome to the **RefriDiagnostics AI Console**.",
            "❄️ **Hey!** Your thermodynamic diagnostics copilot is ready.",
            "👋 **Hi!** How can I assist you with your refrigerator diagnostics today?",
        ])
        return f"""{chosen}

* 📡 **Live System State**: **{status}**
* ⚡ **Operating COP**: **{cop:.2f}**
* 🌡️ **Cabinet Temperature**: **{temp:.1f} °C**

---
💡 **Try asking:**
- ⚡ *"What is the current system status and COP?"*
- 📐 *"Explain how the COP formula works."*
- 🧠 *"Tell me about the PatchTST model architecture."*
- ❓ *"What can I ask?"*"""

    def _handle_self_introduction(self) -> str:
        return """### 🤖 About RefriDiagnostics AI Copilot

I am your **Thermodynamic Diagnostic & Predictive Maintenance Assistant**, built for vapor-compression refrigeration systems.

#### 🌟 Core Capabilities:
1. **🔍 Real-Time Fault Diagnosis**: Interprets 128-step predictions from the **PatchTST Transformer** (`ibm-granite/granite-timeseries-patchtst`), covering `NORMAL` plus 12 fault conditions up to 20 minutes ahead.
2. **📐 Thermodynamic Calculations**: Explains **COP** ($Q_{evap}/P_{comp}$), **Pressure Ratio** ($P_{dis}/P_{suc}$), **Temperature Lift**, **Superheat**, **Subcooling**, and all 9 engineered features.
3. **🛠️ Actionable Maintenance Protocols**: Step-by-step repair procedures for condenser fouling, refrigerant leaks, overcharge, compressor inefficiency, evaporator fan faults, and sensor drift."""

    def _handle_questions_menu(self) -> str:
        return """### 📋 What Can You Ask Me?

#### 1. 📡 Live Dashboard & Telemetry
* *"What is the current system status and COP?"*
* *"How is health score calculated?"*

#### 2. 📐 Thermodynamic Principles & Features
* *"How is Coefficient of Performance (COP) calculated?"*
* *"What is Pressure Ratio / Temperature Lift?"*
* *"How do you calculate Superheat and Subcooling?"*
* *"What thermodynamic features are engineered in this project?"*
* *"What are the full forms of T_evap_sat, P_suc, and RLA?"*

#### 3. 🧠 AI Model & Forecasting
* *"Tell me about the PatchTST model architecture."*
* *"How is the target variable future_fault calculated?"*
* *"Explain the 13 fault categories."*

#### 4. 🔧 Fault Troubleshooting & Applications
* *"How do I fix severe condenser fouling?"*
* *"What are the symptoms of refrigerant undercharge?"*
* *"Why is SENSOR_DRIFT_MINUS high risk in medical storage?"*"""

    def _handle_wellbeing(self, context: Optional[Dict[str, Any]]) -> str:
        status = context.get("status", "Nominal") if context else "Nominal"
        cop = context.get("cop_val", 3.0) if context else 3.0
        health = context.get("health_score", 100) if context else 100
        return f"""I'm running smoothly, thank you for asking! 🚀

* **System State**: **{status}**
* **System Health Score**: **{health}%**
* **Active COP**: **{cop:.2f}**

How can I help you analyze your refrigeration telemetry today?"""

    def _handle_model_info(self, context: Optional[Dict[str, Any]]) -> str:
        specs = (context or {}).get("model_specs", {})
        d_model = specs.get("d_model", 128)
        num_layers = specs.get("num_layers", 3)
        num_heads = specs.get("num_heads", 16)
        patch_len = specs.get("patch_length", 12)
        num_channels = specs.get("num_channels", 26)
        total_params = specs.get("total_params", 639_885)
        val_acc = specs.get("val_accuracy", "85.73%")

        return f"""### 🧠 PatchTST Foundation Model Specifications

The diagnostic engine is powered by **PatchTST (Patch Time-Series Transformer)**:

* **Foundation Backbone**: Pre-trained `ibm-granite/granite-timeseries-patchtst` fine-tuned on run-isolated refrigeration sequences.
* **Context Window**: **128** continuous 1-minute time steps (`FUTURE_STEP = 20` min early warning).
* **Patching**: **{patch_len}-step** temporal patches across **{num_channels}** synchronized sensor & thermodynamic channels.
* **Transformer Backbone**: **{num_layers}** encoder layers, **{num_heads}** attention heads, $d_{{model}} = {d_model}$.
* **Trainable Parameters**: **{total_params:,}** | **Validation Accuracy**: **{val_acc}** (13 classes).

Grouping consecutive steps into patches preserves local thermal/pressure trends while reducing attention overhead compared to point-wise transformers."""

    def _format_status_report(self, context: Optional[Dict[str, Any]]) -> str:
        if not context:
            return "⚠️ No active telemetry is currently loaded. Upload a telemetry CSV or choose a sample run in the sidebar."

        cop = context.get("cop_val", 3.0)
        temp = context.get("temp_val", 4.0)
        status = context.get("status", "Nominal")
        health = context.get("health_score", 100)
        pred = context.get("latest_pred", "NORMAL")
        prob = context.get("latest_prob", 0.95)
        cop_eval = (
            "Optimal Efficiency (>= 3.0)" if cop >= 3.0
            else "Degraded Efficiency (1.5 - 3.0)" if cop >= 1.5
            else "Critical Efficiency Loss (< 1.5)"
        )

        return f"""### 📊 Live Diagnostic Telemetry Report

| Metric | Current Value | Evaluation |
|:---|:---:|:---|
| **Detected Condition** | **`{pred}`** | Confidence: **{prob:.1%}** |
| **System State** | **{status}** | Status Flag |
| **Health Score** | **{health}%** | Overall System Integrity |
| **Operating COP** | **{cop:.2f}** | {cop_eval} |
| **Cabinet Storage Temp** | **{temp:.1f} °C** | Target: ~3.0 to 5.0 °C |

#### 💡 Practical Recommendation:
{self._get_recommendation_for_fault(pred)}"""

    @staticmethod
    def _get_recommendation_for_fault(fault: str) -> str:
        fault_upper = fault.upper()
        for prefix, text in FAULT_RECOMMENDATIONS.items():
            if prefix in fault_upper:
                return text
        return "Inspect refrigeration high-side and low-side gauges and compare against manufacturer enthalpy charts."

    # -----------------------------------------------------------------
    # Domain Knowledge Matching
    # -----------------------------------------------------------------
    def _match_domain_knowledge(self, q: str, context: Optional[Dict[str, Any]]) -> Optional[str]:
        if any(p in q for p in ("what model", "which model", "model architecture", "patchtst architecture", "tell me about the patchtst", "how does patchtst", "how does the patchtst", "how does the pre-trained patchtst")):
            return self._handle_model_info(context)

        if any(p in q for p in ("full form", "stands for", "meaning of", "abbreviation", "acronym", "full name")):
            matches = [desc for key, desc in FULL_FORMS.items() if key in q]
            if matches:
                return "### 📖 Parameter Abbreviations & Full Forms\n\n" + "\n\n".join(f"* {m}" for m in matches)
            return "### 📖 Common System Abbreviations & Full Forms\n\n" + "\n".join(f"* {desc}" for desc in FULL_FORMS.values())

        if re.search(r"\b(cop|coefficient of performance|efficiency formula)\b", q):
            cop = context.get("cop_val", 3.0) if context else 3.0
            state_txt = "Optimal Efficiency" if cop >= 3.0 else "Moderate Degradation" if cop >= 1.5 else "Severe Efficiency Loss"
            return f"""### 📐 Coefficient of Performance (COP)

$$\\text{{COP}} = \\frac{{Q_{{evap}}}}{{P_{{comp}}}}$$

* **$Q_{{evap}}$**: Cooling capacity absorbed from the cabinet (Watts).
* **$P_{{comp}}$**: Electrical power consumed by the compressor (Watts).
* **Current Dashboard COP**: **{cop:.2f}** ({state_txt}).

#### Thresholds:
* **$\\text{{COP}} \\ge 3.0$**: Optimal efficiency.
* **$1.5 \\le \\text{{COP}} < 3.0$**: Moderate degradation.
* **$\\text{{COP}} < 1.5$**: Critical efficiency collapse."""

        if "pressure ratio" in q or "pressratio" in q:
            return """### 📐 Pressure Ratio (`PressRatio`)

$$\\text{PressRatio} = \\frac{P_{dis}}{P_{suc} + 10^{-5}}$$

* **Nominal Range**: **6.0 to 8.5**
* **High Ratio (> 9.5)**: Dirty condenser coils, restriction, or non-condensable gases.
* **Low Ratio (< 4.5)**: Worn compressor reed valves (`COMP_INEFFICIENCY`) or severe undercharge."""

        if "superheat" in q or "subcooling" in q:
            return """### 🌡️ Superheat & Subcooling Guide

#### 1. Operating Superheat (SH)
$$\\text{SH} = T_{suc} - T_{evap,sat}$$
* **Nominal**: **5 K to 10 K** (ensures dry vapor enters compressor).
* **High (> 15 K)**: Refrigerant undercharge or starving TXV.
* **Low (< 3 K)**: Liquid floodback risk.

#### 2. Operating Subcooling (SC)
$$\\text{SC} = T_{cond,sat} - T_{liquid}$$
* **Nominal**: **3 K to 8 K**.
* **Low**: Refrigerant leak / undercharge.
* **High**: System overcharge or liquid-line restriction."""

        if "temperature lift" in q or "templift" in q:
            return """### 🌡️ Temperature Lift (`TempLift`)

$$\\text{TempLift} = T_{cond,sat} - T_{evap,sat}$$

* Measures the thermal span between condenser heat rejection and evaporator heat absorption.
* Elevated temperature lift increases compressor work and sharply lowers $\\text{COP}$ (commonly driven by condenser fouling)."""

        if any(p in q for p in ("target variable", "future_fault", "how fault is calculated", "how is fault calculated")):
            return """### 🎯 Target Variable Formulation (`future_fault`)

* **Categories**: 13 discrete classes (`NORMAL` + 12 fault modes).
* **Early-Warning Horizon**: **20 minutes ahead** (`FUTURE_STEP = 20`).
* **Run-Isolated Shift**: Within each `run_id`, encoded labels are shifted forward by `-20` steps (`df.groupby("run_id")["fault_encoded"].shift(-20)`) so telemetry from one run never leaks into another."""

        if any(p in q for p in ("engineered", "thermodynamic feature", "domain feature", "pressdiff", "powerperhz")):
            return """### ⚙️ Thermodynamic Domain Feature Engineering

9 domain features are computed per 1-minute step alongside raw telemetry:
1. `PressRatio` = $P_{dis} / (P_{suc} + 10^{-5})$
2. `PressDiff` = $P_{dis} - P_{suc}$
3. `TempLift` = $T_{cond\\_sat} - T_{evap\\_sat}$
4. `T_error` = $T_{cab} - T_{set}$
5. `Sensor_Delta` = $T_{cab\\_meas} - T_{cab}$
6. `PowerPerHz` = $P_{comp} / (N_{comp} + 10^{-5})$
7. `DischargeLoad` = $P_{dis} / (P_{comp} + 10^{-5})$
8. `EvapLoad` = $Q_{evap} / (P_{comp} + 10^{-5})$
9. `CondenserThermalResistanceProxy` = $(T_{cond\\_sat} - T_{cab}) / (P_{comp} + 10^{-5})$"""

        if any(p in q for p in ("13 fault", "fault categories", "fault classes", "list of faults", "types of fault")):
            return """### 📋 The 13 Diagnostic Categories

| Class | Category | Primary Signature |
| :--- | :--- | :--- |
| `NORMAL` | Healthy operation | Balanced pressures & high COP |
| `COND_FOUL_MILD` / `SEVERE` | Condenser fouling | Elevated $T_{cond\\_sat}$ and $P_{dis}$ |
| `EVAP_FAN_DEG` / `FAIL` | Evaporator fan fault | Very low $T_{evap\\_sat}$, rising $T_{cab}$ |
| `UNDERCHARGE_MILD` / `SEVERE` | Refrigerant leak | Low $P_{suc}$, high superheat, low COP |
| `OVERCHARGE` | Excess refrigerant | High $P_{dis}$, high subcooling, slugging risk |
| `SENSOR_DRIFT_PLUS` / `MINUS` | Thermostat probe drift | Non-zero `Sensor_Delta` ($T_{cab\\_meas} - T_{cab}$) |
| `COMP_INEFFICIENCY` | Valve / compression wear | High $P_{suc}$ + low $P_{dis}$, low `PressRatio` |
| `NON_CONDENSABLES` | Air / moisture in loop | Elevated head pressure & erratic TXV |
| `UNDERCHARGE_AND_COND_FOUL` | Combined fault | Counteracting pressures masking severe COP loss |"""

        if any(p in q for p in ("health score", "health index")):
            return """### 📊 Health Index Thresholds

* **100%**: `NORMAL` (Optimal)
* **70%–80%**: Mild faults (`COND_FOUL_MILD`, `UNDERCHARGE_MILD`, `EVAP_FAN_DEG`, `SENSOR_DRIFT_*`)
* **40%–50%**: Moderate-to-severe (`COND_FOUL_SEVERE`, `OVERCHARGE`, `COMP_INEFFICIENCY`, `NON_CONDENSABLES`)
* **20%–35%**: Critical (`EVAP_FAN_FAIL`, `UNDERCHARGE_SEVERE`, `UNDERCHARGE_AND_COND_FOUL`)"""

        if any(p in q for p in ("sector", "medical", "vaccine", "hospital", "cold storage", "hotel", "use case")):
            return """### 🏭 Sector-Specific Applications

* **Medical & Pharmaceutical (+2°C to +8°C)**: Prevents silent spoilage from `SENSOR_DRIFT_MINUS`, `EVAP_FAN_FAIL`, and `UNDERCHARGE_SEVERE`.
* **Industrial Cold Storage**: Prevents 30–50% energy penalties and compressor burnout from `COND_FOUL_SEVERE`, `COMP_INEFFICIENCY`, and `NON_CONDENSABLES`.
* **Hotels & Retail Display**: Separates normal `door_open` thermal loads from actual refrigerant leaks (`UNDERCHARGE_MILD`) and frost buildup."""

        # Specific fault deep-dive guides (support both fault codes and natural language phrases)
        fault_aliases = {
            "sensor_drift": ("sensor_drift", "sensor drift", "thermostat drift"),
            "undercharge": ("undercharge", "refrigerant leak", "low charge"),
            "cond_foul": ("cond_foul", "condenser fouling", "dirty condenser", "fouling"),
            "evap_fan": ("evap_fan", "evaporator fan", "evap fan"),
            "overcharge": ("overcharge", "excess refrigerant"),
            "comp_inefficiency": ("comp_inefficiency", "compressor inefficiency", "valve blowby"),
            "non_condensables": ("non_condensables", "non-condensable", "non condensable", "air in circuit"),
        }
        for key, aliases in fault_aliases.items():
            if any(alias in q for alias in aliases):
                return FAULT_GUIDES[key]

        return None

    # -----------------------------------------------------------------
    # Gemini Flash Fast API Caller
    # -----------------------------------------------------------------
    def _call_gemini_fast(
        self,
        query: str,
        context: Optional[Dict[str, Any]],
        chat_history: Optional[List[Dict[str, str]]],
    ) -> Optional[str]:
        telemetry_summary = ""
        if context:
            telemetry_summary = (
                f"Live Dashboard Telemetry -> Status: {context.get('status')}, "
                f"Predicted Class: {context.get('latest_pred')} ({context.get('latest_prob', 0):.1%}), "
                f"COP: {context.get('cop_val', 3.0):.2f}, Cabinet Temp: {context.get('temp_val', 4.0):.1f}°C, "
                f"Health Score: {context.get('health_score', 100)}%."
            )

        history_lines = []
        if chat_history:
            for turn in chat_history[-6:]:
                role = "User" if turn.get("role") == "user" else "Assistant"
                history_lines.append(f"{role}: {turn.get('content', '')[:400]}")
        history_block = "\n".join(history_lines)
        history_section = f"Recent conversation:\n{history_block}\n\n" if history_block else ""

        system_instruction = (
            "You are RefriDiagnostics AI Copilot, an expert in refrigeration thermodynamics, "
            "PatchTST time-series fault diagnostics (13 classes, 128-step context, 20-min forecast horizon), "
            "and HVAC/R predictive maintenance. Be concise, practical, and reference the live telemetry when relevant. "
            "Use markdown and LaTeX for formulas."
        )
        user_prompt = f"{telemetry_summary}\n\n{history_section}User: {query}".strip()

        try:
            from google.genai import types

            client = self._get_client()
            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.3,
                max_output_tokens=700,
            )
            for model_name in PRIMARY_MODELS:
                try:
                    res = client.models.generate_content(
                        model=model_name,
                        contents=user_prompt,
                        config=config,
                    )
                    if res and res.text:
                        self.last_error = None
                        return res.text.strip()
                except Exception as exc:
                    self.last_error = f"{model_name}: {exc}"
                    continue
        except Exception as exc:
            self.last_error = str(exc)

        return None

    @staticmethod
    def _generate_helpful_fallback(
        query: str,
        context: Optional[Dict[str, Any]],
        last_error: Optional[str] = None,
    ) -> str:
        status = context.get("status", "Nominal") if context else "Nominal"
        cop = context.get("cop_val", 3.0) if context else 3.0
        err_note = f"\n\n> ⚠️ **Gemini API note**: `{last_error}`" if last_error else ""
        return f"""I see you're asking about: *"{query}"*.

* 📡 **Live System State**: **{status}** (COP: **{cop:.2f}**)

**Try asking about:**
- ⚡ *"What is the current operating status and COP?"*
- 📐 *"How is Coefficient of Performance (COP) formulated?"*
- 🌡️ *"What is normal Superheat and Subcooling?"*
- 🧠 *"Tell me about the PatchTST model architecture."*
- 🔧 *"Explain condenser fouling / refrigerant undercharge / sensor drift."*

*(Tip: Add a valid Google Gemini API key in `.env` or the configuration panel above for open-ended LLM answers.)*{err_note}"""


_assistant_engine: Optional[ThermodynamicAssistantEngine] = None


def get_assistant_engine(api_key: Optional[str] = None) -> ThermodynamicAssistantEngine:
    global _assistant_engine
    if _assistant_engine is None:
        _assistant_engine = ThermodynamicAssistantEngine(api_key=api_key)
    elif api_key is not None:
        _assistant_engine.set_api_key(api_key)
    return _assistant_engine
