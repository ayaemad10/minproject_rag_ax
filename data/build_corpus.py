"""
build_corpus.py
Generates the AX Space Technologies engineering document corpus (data/documents.json)
and the evaluation query set with ground truth (data/queries.json).

This corpus is fictional and self-authored for AX Space Technologies. It intentionally
contains:
  - Two current/outdated document pairs that conflict with each other (Task 1)
  - Three "paraphrase trap" documents that share vocabulary with a semantically
    different document, to stress-test retrievers on paraphrased queries (Task 1)
"""

import json
import os

DOCS = [
    {
        "document_id": "DOC-001",
        "title": "CubeSat Design Specification (CDS) v14",
        "doc_type": "Design Specification",
        "effective_date": "2024-01-15",
        "is_current": True,
        "supersedes": "DOC-002",
        "text": (
            "This CubeSat Design Specification defines the mechanical, electrical, and "
            "operational envelope for CubeSats developed under the AX Space Technologies "
            "standard deployer program. A 3U CubeSat shall not exceed a mass of 6.0 "
            "kilograms fully loaded, an increase from earlier revisions to accommodate "
            "denser propulsion and battery packages. Envelope dimensions remain fixed at "
            "100 x 100 x 340.5 millimeters for a 3U form factor, with rail width of 8.5 "
            "millimeters minimum contact along the deployer rails. The center of gravity "
            "must remain within 2 centimeters of the geometric center along the X and Y "
            "axes. Remove-before-flight pins, deployment switches, and inhibit circuits "
            "must comply with two independent inhibits between battery and any deployable "
            "or RF-emitting device. This specification supersedes CDS v13 and is the "
            "current authoritative mass and envelope reference for all new CubeSat "
            "missions at AX Space Technologies."
        ),
    },
    {
        "document_id": "DOC-002",
        "title": "CubeSat Design Specification (CDS) v13",
        "doc_type": "Design Specification",
        "effective_date": "2021-06-01",
        "is_current": False,
        "superseded_by": "DOC-001",
        "text": (
            "This CubeSat Design Specification defines the mechanical and electrical "
            "envelope for CubeSats developed under the AX Space Technologies standard "
            "deployer program. A 3U CubeSat shall not exceed a mass of 4.0 kilograms "
            "fully loaded. Envelope dimensions are fixed at 100 x 100 x 340.5 millimeters "
            "for a 3U form factor, with rail width of 8.5 millimeters minimum contact "
            "along the deployer rails. The center of gravity must remain within 2 "
            "centimeters of the geometric center along the X and Y axes. This revision "
            "has been superseded by CDS v14, which raises the allowable 3U mass to 6.0 "
            "kilograms; designs relying on the 4.0 kilogram limit in this document are "
            "out of date and should be re-verified against the current specification."
        ),
    },
    {
        "document_id": "DOC-003",
        "title": "ADCS Design Guide: Reaction Wheel Sizing",
        "doc_type": "Design Guide",
        "effective_date": "2023-09-10",
        "is_current": True,
        "text": (
            "This guide describes the process for sizing reaction wheels for the "
            "Attitude Determination and Control Subsystem (ADCS) on AX Space "
            "Technologies spacecraft. Reaction wheel torque and momentum capacity are "
            "derived from the worst-case disturbance torque envelope, including "
            "aerodynamic drag, solar radiation pressure, gravity-gradient torque, and "
            "magnetic residual dipole interaction with the geomagnetic field. Designers "
            "should size wheel momentum storage to absorb at least one full orbit of "
            "cyclic disturbance torque before a desaturation maneuver is required, and "
            "size peak torque to meet the fastest required slew rate with 30 percent "
            "margin. Wheel selection also considers bus voltage, jitter requirements for "
            "imaging payloads, and redundancy: three-wheel orthogonal configurations "
            "provide no redundancy against a single wheel failure, so four-wheel skewed "
            "configurations are preferred for missions requiring fault tolerance."
        ),
    },
    {
        "document_id": "DOC-004",
        "title": "Power Budget Margin Policy v2",
        "doc_type": "Engineering Policy",
        "effective_date": "2024-03-01",
        "is_current": True,
        "supersedes": "DOC-005",
        "text": (
            "This policy establishes the required power margin for all AX Space "
            "Technologies spacecraft power budgets. At Preliminary Design Review, the "
            "power budget shall carry a minimum margin of 20 percent between predicted "
            "orbit-average generation and predicted orbit-average load, including duty "
            "cycle of all subsystems and payloads. At Critical Design Review, the "
            "margin may be reduced to no less than 15 percent as loads mature. This "
            "policy raises the PDR margin requirement from the 10 percent specified in "
            "the prior revision, in response to on-orbit anomalies traced to "
            "insufficient margin during eclipse seasons. This document supersedes Power "
            "Budget Margin Policy v1 and is the current governing requirement."
        ),
    },
    {
        "document_id": "DOC-005",
        "title": "Power Budget Margin Policy v1",
        "doc_type": "Engineering Policy",
        "effective_date": "2020-02-14",
        "is_current": False,
        "superseded_by": "DOC-004",
        "text": (
            "This policy establishes the required power margin for all AX Space "
            "Technologies spacecraft power budgets. At Preliminary Design Review, the "
            "power budget shall carry a minimum margin of 10 percent between predicted "
            "orbit-average generation and predicted orbit-average load. At Critical "
            "Design Review, margin may be reduced to no less than 5 percent. This "
            "revision has been superseded by Power Budget Margin Policy v2, which raises "
            "the PDR margin requirement to 20 percent; programs still budgeting to the "
            "10 percent figure in this document are working to an out-of-date "
            "requirement."
        ),
    },
    {
        "document_id": "DOC-006",
        "title": "Propulsion System Safety Procedures: Cold Gas Thrusters",
        "doc_type": "Safety Procedure",
        "effective_date": "2023-05-20",
        "is_current": True,
        "text": (
            "This procedure governs safe handling, testing, and operation of cold gas "
            "propulsion systems on AX Space Technologies spacecraft. Propellant tanks "
            "must be pressure-tested to 1.5 times maximum expected operating pressure "
            "before integration, with proof pressure held for a minimum of five "
            "minutes. All thruster valves require two independent normally-closed "
            "inhibits in series, each commanded by a separate flight computer output, to "
            "prevent inadvertent firing during ground handling or ascent. Personnel "
            "working near a pressurized propulsion module must maintain a keep-out zone "
            "and wear appropriate blast-shielding per facility safety rules. Thruster "
            "firings during commissioning are limited to short pulses under 50 "
            "milliseconds until closed-loop attitude response has been validated."
        ),
    },
    {
        "document_id": "DOC-007",
        "title": "Ground Station Operations Manual: Antenna Handoff Procedures",
        "doc_type": "Operations Manual",
        "effective_date": "2022-11-05",
        "is_current": True,
        "text": (
            "This manual describes the procedure for handing off spacecraft tracking "
            "between AX Space Technologies ground stations during a single pass or "
            "across a multi-station contact window. Prior to acquisition of signal, the "
            "receiving station's antenna controller shall be loaded with the current "
            "two-line element set and begin tracking in program mode at least two "
            "minutes before predicted rise. Handoff between two stations during an "
            "overlapping visibility window requires the losing station to confirm "
            "telemetry lock has been reestablished at the gaining station before "
            "de-configuring its own uplink chain, to avoid a gap in command capability. "
            "All handoffs are logged in the pass report with signal strength and "
            "Doppler residuals at the handoff time."
        ),
    },
    {
        "document_id": "DOC-008",
        "title": "Telemetry Data Format Specification",
        "doc_type": "Technical Specification",
        "effective_date": "2023-02-18",
        "is_current": True,
        "text": (
            "This specification defines the structure of telemetry (TM) and telecommand "
            "(TC) packets exchanged between AX Space Technologies spacecraft and ground "
            "systems, based on the CCSDS Space Packet Protocol. Each telemetry packet "
            "consists of a 6-byte primary header containing version, packet type, "
            "application process identifier, and sequence count, followed by a secondary "
            "header with an onboard timestamp, and a variable-length data field limited "
            "to 4096 bytes. Housekeeping telemetry is downlinked at a nominal rate of 1 "
            "hertz during normal operations. Telecommands require a checksum in the "
            "packet trailer and are only executed after the onboard command verification "
            "unit confirms the checksum and command sequence number match the expected "
            "next value, rejecting out-of-sequence commands."
        ),
    },
    {
        "document_id": "DOC-009",
        "title": "Collision Avoidance Procedure",
        "doc_type": "Operations Procedure",
        "effective_date": "2024-06-01",
        "is_current": True,
        "text": (
            "This procedure defines how AX Space Technologies mission operations "
            "responds to conjunction data messages (CDMs) indicating a close approach "
            "with another space object. When the probability of collision (Pc) reported "
            "in a CDM exceeds 1 in 10,000, the operations team places the affected "
            "spacecraft on watch and requests an updated CDM ahead of the time of "
            "closest approach. If Pc exceeds 1 in 1,000 inside 24 hours of closest "
            "approach, an avoidance maneuver is planned and executed using the "
            "propulsion system, targeting a miss distance increase sufficient to reduce "
            "Pc below 1 in 100,000. All maneuver decisions and the CDM history that "
            "triggered them are logged and reported to the space situational awareness "
            "provider after the event."
        ),
    },
    {
        "document_id": "DOC-010",
        "title": "Space Debris Mitigation Guidelines",
        "doc_type": "Engineering Policy",
        "effective_date": "2023-08-12",
        "is_current": True,
        "text": (
            "These guidelines implement orbital debris mitigation practice for all AX "
            "Space Technologies missions, consistent with international debris "
            "mitigation standards. Spacecraft operating in low Earth orbit must be "
            "designed for post-mission disposal such that atmospheric reentry occurs "
            "within 25 years of end of mission, either through natural orbital decay or "
            "an active deorbit maneuver using remaining propellant. End-of-mission "
            "procedures require passivation of all stored energy sources, including "
            "venting propellant tanks, discharging batteries to a safe state of charge, "
            "and disabling pressure vessels, to eliminate the risk of on-orbit "
            "fragmentation after mission end. Mission designers must submit a debris "
            "mitigation assessment at Preliminary Design Review documenting the planned "
            "disposal approach and expected orbital lifetime."
        ),
    },
    {
        "document_id": "DOC-011",
        "title": "Orbital Mechanics Reference: Two-Line Element Handling",
        "doc_type": "Reference Document",
        "effective_date": "2022-04-30",
        "is_current": True,
        "text": (
            "This reference explains how AX Space Technologies flight dynamics "
            "personnel handle Two-Line Element (TLE) sets for orbit propagation and "
            "pass prediction. TLEs are retrieved for each tracked object and propagated "
            "using the SGP4 analytical propagator, which is valid for near-Earth objects "
            "with orbital periods under approximately 225 minutes. TLE accuracy degrades "
            "over time, typically by one to a few kilometers per day, so a TLE older "
            "than five days should not be used for antenna pointing without cross-check "
            "against a fresher element set or ranging data. Flight dynamics analysts "
            "maintain an internal element set history for each spacecraft to detect "
            "sudden epoch discontinuities that may indicate an undocumented maneuver."
        ),
    },
    {
        "document_id": "DOC-012",
        "title": "Launch Operations Checklist: Pre-Launch Readiness Review",
        "doc_type": "Operations Checklist",
        "effective_date": "2024-02-08",
        "is_current": True,
        "text": (
            "This checklist governs the Pre-Launch Readiness Review conducted by AX "
            "Space Technologies before any spacecraft is delivered for integration onto "
            "a launch vehicle. Required closure items include final mass properties "
            "measurement within 1 percent of the value used in the launch vehicle "
            "coupled loads analysis, verification that all deployment inhibits remain "
            "in the safe state until separation, confirmation that flight software "
            "version matches the version verified in the final system test campaign, "
            "and a battery state-of-charge within the range specified by the launch "
            "provider for the time between fueling and orbit insertion. The review board "
            "must sign off on all open work orders or explicitly waive them before "
            "readiness is declared."
        ),
    },
    {
        "document_id": "DOC-013",
        "title": "Spacecraft Safety Requirements: Fault Detection, Isolation and Recovery",
        "doc_type": "Safety Requirement",
        "effective_date": "2023-12-01",
        "is_current": True,
        "text": (
            "This document establishes the Fault Detection, Isolation and Recovery "
            "(FDIR) philosophy required for all AX Space Technologies spacecraft. Every "
            "subsystem must implement onboard fault detection for at least the failure "
            "modes identified in its subsystem FMEA as credible and mission-critical. "
            "Upon detection of a fault that threatens spacecraft survival, such as loss "
            "of attitude knowledge, negative power balance, or thermal limit violation, "
            "the flight software shall autonomously command the spacecraft into a "
            "predefined safe mode within a bounded response time appropriate to the "
            "fault, without requiring ground intervention. Safe mode configuration "
            "prioritizes power-positive attitude, minimal non-essential loads, and "
            "reliable low-rate communication to the ground for recovery planning."
        ),
    },
    {
        "document_id": "DOC-014",
        "title": "Communication Systems Design: UHF/S-band Link Budget",
        "doc_type": "Design Document",
        "effective_date": "2023-07-22",
        "is_current": True,
        "text": (
            "This document presents the link budget methodology for AX Space "
            "Technologies UHF uplink and S-band downlink communication systems. The "
            "link budget accounts for transmit power, antenna gain at both ends, free "
            "space path loss at the operating frequency and slant range, atmospheric and "
            "rain attenuation, polarization mismatch loss, and receiver noise "
            "temperature, combined to produce a carrier-to-noise ratio compared against "
            "the demodulator threshold. Missions must maintain a minimum link margin of "
            "3 decibels at the worst-case elevation angle and range for the mission "
            "orbit. S-band downlink data rates are selected based on the achievable "
            "margin at a 10 degree minimum elevation angle, with adaptive data rate "
            "switching used where the ground station supports it."
        ),
    },
    {
        "document_id": "DOC-015",
        "title": "Mission Operations Concept: Contingency and Safe Mode Procedures",
        "doc_type": "Operations Concept",
        "effective_date": "2024-04-19",
        "is_current": True,
        "text": (
            "This document describes mission operations response when a spacecraft "
            "autonomously enters safe mode or when ground controllers command entry into "
            "safe mode as a contingency response. On confirmation of safe mode entry via "
            "the beacon or first acquired telemetry, the operations team convenes an "
            "anomaly review, freezes routine commanding, and begins a structured "
            "recovery procedure that first reestablishes full telemetry, then verifies "
            "power and thermal state, then re-enables subsystems one at a time in a "
            "defined order, confirming nominal status at each step before proceeding. "
            "Return to normal operations requires sign-off from the mission operations "
            "manager and is documented in an anomaly report describing root cause and "
            "corrective action, if identified."
        ),
    },
    {
        "document_id": "DOC-016",
        "title": "Engineering Change Request Procedure",
        "doc_type": "Engineering Procedure",
        "effective_date": "2022-01-10",
        "is_current": True,
        "text": (
            "This procedure governs how design changes are proposed, evaluated, and "
            "approved after a subsystem design has been baselined at AX Space "
            "Technologies. Any change to a baselined interface, requirement, or "
            "verified design must be submitted as an Engineering Change Request (ECR) "
            "describing the change, its rationale, and its impact on mass, power, "
            "schedule, and verification status. Changes affecting a safety-critical "
            "function, including any inhibit, FDIR response, or propulsion interface, "
            "require review by the safety engineering board in addition to the systems "
            "engineering board. An approved ECR is closed only after the affected "
            "verification artifacts, such as test procedures or analysis reports, have "
            "been updated to reflect the change."
        ),
    },
    {
        "document_id": "DOC-017",
        "title": "Battery Thermal Management Procedure",
        "doc_type": "Operations Procedure",
        "effective_date": "2023-10-03",
        "is_current": True,
        "text": (
            "This procedure defines thermal management requirements for lithium-ion "
            "battery packs on AX Space Technologies spacecraft, distinct from the "
            "electrical power budgeting covered elsewhere. Battery cells must be "
            "maintained between 0 and 30 degrees Celsius during charging and between "
            "minus 20 and 45 degrees Celsius during discharge, using heater control "
            "loops with independent primary and backup thermostats. If a battery "
            "temperature sensor reads outside the safe charge range, the power system "
            "shall autonomously inhibit charging until temperature returns within "
            "range, independent of any commanded power margin or budget setting. "
            "Thermal vacuum testing must demonstrate heater duty cycle margin of at "
            "least 20 percent at the coldest predicted eclipse case."
        ),
    },
    {
        "document_id": "DOC-018",
        "title": "Attitude Determination Sensor Calibration",
        "doc_type": "Procedure",
        "effective_date": "2024-05-14",
        "is_current": True,
        "text": (
            "This procedure describes on-orbit calibration of attitude determination "
            "sensors, including star trackers, sun sensors, and magnetometers, and is "
            "distinct from reaction wheel sizing for attitude control. Star tracker "
            "boresight alignment relative to the spacecraft body frame is calibrated by "
            "comparing tracker-reported quaternions against an independent attitude "
            "solution over a set of representative orientations, solving for a fixed "
            "misalignment matrix. Magnetometer calibration corrects for hard-iron and "
            "soft-iron bias introduced by nearby spacecraft electronics by fitting "
            "measured field magnitude across a full attitude motion to the known local "
            "geomagnetic field strength. Calibration parameters are uploaded as a "
            "table to the ADCS flight software and are revalidated after any major "
            "configuration change near the sensors."
        ),
    },
    {
        "document_id": "DOC-019",
        "title": "Ground Segment Cybersecurity Policy",
        "doc_type": "Engineering Policy",
        "effective_date": "2023-11-27",
        "is_current": True,
        "text": (
            "This policy establishes cybersecurity requirements for AX Space "
            "Technologies ground segment systems that command spacecraft. All "
            "telecommand paths must be authenticated using a shared command "
            "authentication key that is rotated at least every 90 days, and command "
            "authentication counters must be independently maintained on the ground and "
            "onboard, rejecting any command with a counter value that does not match "
            "the expected next value. Mission control network segments used for "
            "commanding must be isolated from general corporate networks by a "
            "one-directional data diode for telemetry export, with no direct inbound "
            "path from the corporate network to the commanding segment."
        ),
    },
    {
        "document_id": "DOC-020",
        "title": "Solar Array Power Generation Analysis Guide",
        "doc_type": "Design Guide",
        "effective_date": "2022-09-15",
        "is_current": True,
        "text": (
            "This guide describes how to compute predicted orbit-average power "
            "generation from body-mounted or deployable solar arrays for AX Space "
            "Technologies spacecraft power budget inputs, feeding directly into the "
            "margin calculation defined in the Power Budget Margin Policy. Generation "
            "is computed cell by cell across the orbit, accounting for eclipse "
            "fraction, sun incidence angle on each panel face as attitude changes "
            "through the orbit, cell degradation over mission life due to radiation, "
            "and a manufacturing and assembly loss factor typically between 5 and 10 "
            "percent. The resulting orbit-average generation number, not the "
            "beginning-of-life peak power, is the figure that must be compared against "
            "orbit-average load when verifying compliance with the required power "
            "margin."
        ),
    },
]

QUERIES = [
    {
        "query_id": "Q01",
        "query": "What is the maximum mass allowed for a 3U CubeSat?",
        "is_paraphrase": False,
        "paraphrase_of": None,
        "ground_truth": ["DOC-001"],
    },
    {
        "query_id": "Q02",
        "query": "How heavy is a 3U CubeSat allowed to be according to the current spec?",
        "is_paraphrase": True,
        "paraphrase_of": "Q01",
        "ground_truth": ["DOC-001"],
    },
    {
        "query_id": "Q03",
        "query": "What power margin is required at Preliminary Design Review?",
        "is_paraphrase": False,
        "paraphrase_of": None,
        "ground_truth": ["DOC-004"],
    },
    {
        "query_id": "Q04",
        "query": "How much reserve should be budgeted for spacecraft power at PDR?",
        "is_paraphrase": True,
        "paraphrase_of": "Q03",
        "ground_truth": ["DOC-004"],
    },
    {
        "query_id": "Q05",
        "query": "At what collision probability does the team execute an avoidance maneuver?",
        "is_paraphrase": False,
        "paraphrase_of": None,
        "ground_truth": ["DOC-009"],
    },
    {
        "query_id": "Q06",
        "query": "What Pc threshold triggers a spacecraft to actually burn to dodge another object?",
        "is_paraphrase": True,
        "paraphrase_of": "Q05",
        "ground_truth": ["DOC-009"],
    },
    {
        "query_id": "Q07",
        "query": "How long after end of mission must a spacecraft reenter the atmosphere?",
        "is_paraphrase": False,
        "paraphrase_of": None,
        "ground_truth": ["DOC-010"],
    },
    {
        "query_id": "Q08",
        "query": "How are reaction wheels sized for the attitude control subsystem?",
        "is_paraphrase": False,
        "paraphrase_of": None,
        "ground_truth": ["DOC-003"],
    },
    {
        "query_id": "Q09",
        "query": "What's the process for choosing reaction wheel torque and momentum capacity?",
        "is_paraphrase": True,
        "paraphrase_of": "Q08",
        "ground_truth": ["DOC-003"],
    },
    {
        "query_id": "Q10",
        "query": "How is the star tracker calibrated on orbit?",
        "is_paraphrase": False,
        "paraphrase_of": None,
        "ground_truth": ["DOC-018"],
    },
    {
        "query_id": "Q11",
        "query": "What is the antenna handoff procedure between two ground stations?",
        "is_paraphrase": False,
        "paraphrase_of": None,
        "ground_truth": ["DOC-007"],
    },
    {
        "query_id": "Q12",
        "query": "What minimum link margin must the S-band downlink maintain?",
        "is_paraphrase": False,
        "paraphrase_of": None,
        "ground_truth": ["DOC-014"],
    },
    {
        "query_id": "Q13",
        "query": "What happens operationally when a spacecraft enters safe mode?",
        "is_paraphrase": False,
        "paraphrase_of": None,
        "ground_truth": ["DOC-015"],
    },
    {
        "query_id": "Q14",
        "query": "What is the FDIR philosophy for spacecraft safety-critical faults?",
        "is_paraphrase": False,
        "paraphrase_of": None,
        "ground_truth": ["DOC-013"],
    },
    {
        "query_id": "Q15",
        "query": "What fields are in the primary header of a telemetry packet?",
        "is_paraphrase": False,
        "paraphrase_of": None,
        "ground_truth": ["DOC-008"],
    },
]

if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(out_dir, "documents.json"), "w") as f:
        json.dump(DOCS, f, indent=2)
    with open(os.path.join(out_dir, "queries.json"), "w") as f:
        json.dump(QUERIES, f, indent=2)
    print(f"Wrote {len(DOCS)} documents and {len(QUERIES)} queries to {out_dir}")
